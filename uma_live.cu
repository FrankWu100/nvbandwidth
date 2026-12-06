// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include "uma_live.h"

namespace {
constexpr unsigned blocks = 256;
constexpr unsigned threads = 256;
constexpr unsigned lanes = blocks*threads;
constexpr unsigned patternA = 0x5a5a5a5au;
constexpr unsigned patternB = 0x3c3c3c3cu;
void checked(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));
}
struct Event {
    cudaEvent_t handle{};
    Event() { checked(cudaEventCreate(&handle), "cudaEventCreate"); }
    ~Event() { if(handle) cudaEventDestroy(handle); }
    Event(const Event&) = delete;
};
__global__ void readKernel(const uint4* data, unsigned* sums, std::size_t n) {
    const unsigned tid = blockIdx.x*blockDim.x+threadIdx.x;
    unsigned sum = 0;
    for (std::size_t i=tid; i<n; i+=gridDim.x*blockDim.x) {
        const uint4 v=data[i];
        sum += v.x+v.y+v.z+v.w;
    }
    sums[tid]=sum;
}
__global__ void writeKernel(uint4* data, std::size_t n, unsigned value) {
    const unsigned tid = blockIdx.x*blockDim.x+threadIdx.x;
    for (std::size_t i=tid; i<n; i+=gridDim.x*blockDim.x)
        data[i]=make_uint4(value,value,value,value);
}
void verify(uint4* data, unsigned* sums, std::size_t n, unsigned value) {
    readKernel<<<blocks,threads>>>(data,sums,n);
    checked(cudaGetLastError(),"live verification launch");
    std::vector<unsigned> host(lanes);
    checked(cudaMemcpy(host.data(),sums,host.size()*sizeof(unsigned),cudaMemcpyDeviceToHost),
            "live checksum copy");
    for (unsigned tid=0; tid<lanes; ++tid) {
        const std::size_t count=tid<n ? 1+(n-1-tid)/lanes : 0;
        const unsigned expected=static_cast<unsigned>(count)*4u*value;
        if(host[tid]!=expected) throw std::runtime_error("Live probe checksum mismatch");
    }
}
}
double umaLiveBandwidth(void* raw, void* scratch, std::size_t bytes, bool write, unsigned iterations) {
    if(!bytes || bytes%sizeof(uint4) || !iterations || iterations>10)
        throw std::runtime_error("Invalid live probe size/iterations");
    auto* data=static_cast<uint4*>(raw);
    auto* sums=static_cast<unsigned*>(scratch);
    const auto n=bytes/sizeof(uint4);
    // Initialize outside the timed window; use GPU memory directly.
    writeKernel<<<blocks,threads>>>(data,n,patternA);
    checked(cudaGetLastError(),"live init launch");
    checked(cudaDeviceSynchronize(),"live init sync");
    Event begin,end;
    std::vector<double> samples;
    for(unsigned i=0;i<iterations;++i) {
        checked(cudaEventRecord(begin.handle),"live start event");
        if(write) writeKernel<<<blocks,threads>>>(data,n,patternB);
        else readKernel<<<blocks,threads>>>(data,sums,n);
        checked(cudaGetLastError(),"live kernel launch");
        checked(cudaEventRecord(end.handle),"live end event");
        checked(cudaEventSynchronize(end.handle),"live kernel sync");
        float ms=0;
        checked(cudaEventElapsedTime(&ms,begin.handle,end.handle),"live elapsed");
        if(!(ms>0)) throw std::runtime_error("Invalid live probe duration");
        samples.push_back(double(bytes)/double(ms)/1e6);
    }
    verify(data,sums,n,write?patternB:patternA);
    std::sort(samples.begin(),samples.end());
    const auto mid=samples.size()/2;
    return samples.size()%2 ? samples[mid] : (samples[mid-1]+samples[mid])/2;
}
