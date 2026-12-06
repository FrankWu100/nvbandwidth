// SPDX-License-Identifier: Apache-2.0
// Experimental RTX Spark CUDA allocation-order comparison.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#include <cuda.h>
#include <vector_types.h>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cwctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include "common.h"
#include "memcpy.h"
#include "uma_compare.h"
#include "uma_live.h"
#include "uma_evidence.h"
#include <optional>

namespace {
using U64 = std::uint64_t;
constexpr U64 MiB = 1024ULL * 1024ULL;
constexpr U64 GiB = 1024ULL * MiB;
constexpr U64 reserve = 8 * GiB;
constexpr U64 cudaReserve = 2 * GiB;
// Space for verification scratch, driver overhead and the next measurement.
constexpr U64 margin = 256 * MiB;
constexpr unsigned growthCeilingPct = 92;
constexpr unsigned maxCpuCopyThreads = 8;
constexpr U64 cpuCopyBufferBytes = 64*MiB;
constexpr U64 cpuCopyChunkBytes = 4*MiB;
constexpr U64 cpuCopyFootprint(unsigned threads) { return 2*cpuCopyBufferBytes*threads; }
static_assert(cpuCopyFootprint(8) == GiB);
static_assert(cpuCopyBufferBytes % cpuCopyChunkBytes == 0);
constexpr unsigned normalCeilingPct = 85;
constexpr unsigned spilloverDiagnosticCeilingPct = 92;
constexpr bool validCommitCeiling(unsigned pct, U64 pressureMiB,
                                  bool direct, bool growPagefile) {
    if (pct < 60 || pct > spilloverDiagnosticCeilingPct) return false;
    if (growPagefile) return !direct && pressureMiB != 0 && pct == normalCeilingPct;
    return pct <= normalCeilingPct || (!direct && pressureMiB != 0);
}
static_assert(validCommitCeiling(80, 0, false, false));
static_assert(validCommitCeiling(92, 65536, false, false));
static_assert(!validCommitCeiling(93, 65536, false, false));
static_assert(!validCommitCeiling(92, 0, false, false));
static_assert(!validCommitCeiling(92, 0, true, false));
static_assert(!validCommitCeiling(92, 65536, false, true));
static_assert(validCommitCeiling(85, 65536, false, true));
// Use hysteresis: a transient crossing of 90% was not enough in v2.4.
// 91% target, 90.5% resume threshold, existing 92% hard ceiling.
constexpr unsigned growthTargetBps = 9100;
constexpr unsigned growthResumeBps = 9050;
constexpr int growthWaitSeconds = 30;
constexpr int maxGrowthWaits = 2;
constexpr bool atLeastCommitBps(U64 commit, U64 limit, unsigned bps) {
    return limit != 0 && static_cast<long double>(commit) * 10000 >=
        static_cast<long double>(limit) * bps;
}
static_assert(!atLeastCommitBps(9001, 10000, growthTargetBps));
static_assert(atLeastCommitBps(9100, 10000, growthTargetBps));
static_assert(!atLeastCommitBps(9049, 10000, growthResumeBps));
static_assert(atLeastCommitBps(9050, 10000, growthResumeBps));
static_assert(!atLeastCommitBps(9100, 0, growthTargetBps));

void checkCuda(CUresult code, const char* where) {
    if (code == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(code, &name);
    throw std::runtime_error(std::string(where) + ": " + (name ? name : std::to_string(code)));
}
void checkPdh(PDH_STATUS code, const char* where) {
    if (code == ERROR_SUCCESS) return;
    std::ostringstream msg;
    msg << where << ": PDH 0x" << std::hex << static_cast<unsigned long>(code);
    throw std::runtime_error(msg.str());
}

struct PrimaryContext {
    CUdevice device;
    CUcontext ctx = nullptr;
    CUcontext previous = nullptr;
    explicit PrimaryContext(CUdevice d) : device(d) {
        checkCuda(cuCtxGetCurrent(&previous), "cuCtxGetCurrent");
        checkCuda(cuDevicePrimaryCtxRetain(&ctx, device), "cuDevicePrimaryCtxRetain");
        CUresult status = cuCtxSetCurrent(ctx);
        if (status != CUDA_SUCCESS) {
            cuDevicePrimaryCtxRelease(device);
            checkCuda(status, "cuCtxSetCurrent");
        }
    }
    ~PrimaryContext() {
        cuCtxSetCurrent(previous);
        cuDevicePrimaryCtxRelease(device);
    }
    PrimaryContext(const PrimaryContext&) = delete;
};

// Three allocation paths; all expose a GPU-accessible pointer. Only the
// host-backed types expose a CPU pointer. Never label device allocation as
// dedicated residency without counter evidence.
enum class Allocation { Device, SharedCached, SharedUncached };
const char* allocationName(Allocation mode) {
    switch (mode) {
    case Allocation::Device: return "device";
    case Allocation::SharedCached: return "shared_cached";
    case Allocation::SharedUncached: return "shared_uncached";
    }
    return "unknown";
}

void* allocateAlignedHost(size_t bytes) {
    // VirtualAlloc2 is exported by KernelBase on Windows versions where
    // Kernel32 has no export for it. Both modules are already loaded.
    using AllocFn = PVOID (WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG,
                                  MEM_EXTENDED_PARAMETER*, ULONG);
    static const AllocFn fn = []() -> AllocFn {
        struct Module { const wchar_t* name; const char* label; };
        const Module modules[] = {
            {L"kernelbase.dll", "KernelBase.dll"},
            {L"kernel32.dll", "Kernel32.dll"}
        };
        std::ostringstream errors;
        for (const auto& module : modules) {
            HMODULE handle = GetModuleHandleW(module.name);
            if (!handle) {
                const DWORD code = GetLastError();
                errors << module.label << " GetModuleHandle=" << code << "; ";
                continue;
            }
            FARPROC proc = GetProcAddress(handle, "VirtualAlloc2");
            if (proc) {
                std::cerr << "UMA: VirtualAlloc2 resolved via " << module.label << '\n';
                return reinterpret_cast<AllocFn>(proc);
            }
            const DWORD code = GetLastError();
            errors << module.label << " GetProcAddress=" << code << "; ";
        }
        throw std::runtime_error("VirtualAlloc2 unavailable: " + errors.str());
    }();
    MEM_ADDRESS_REQUIREMENTS requirements{};
    requirements.Alignment = 2 * MiB;
    MEM_EXTENDED_PARAMETER param{};
    param.Type = MemExtendedParameterAddressRequirements;
    param.Pointer = &requirements;
    void* p = fn(GetCurrentProcess(), nullptr, bytes, MEM_RESERVE | MEM_COMMIT,
                 PAGE_READWRITE, &param, 1);
    if (!p) throw std::runtime_error("VirtualAlloc2 failed: " + std::to_string(GetLastError()));
    if (reinterpret_cast<std::uintptr_t>(p) % (2*MiB) != 0) {
        VirtualFree(p, 0, MEM_RELEASE);
        throw std::runtime_error("VirtualAlloc2 base is not 2 MiB aligned");
    }
    return p;
}

class ProbeBuffer final : public MemcpyBuffer {
    CUcontext ctx_;
    Allocation mode_;
    void* host_ = nullptr;
    bool registered_ = false;
    void cleanup() noexcept {
        cuCtxSetCurrent(ctx_);
        CUresult r = CUDA_SUCCESS;
        if (mode_ == Allocation::Device) {
            if (buffer) r = cuMemFree(reinterpret_cast<CUdeviceptr>(buffer));
        } else if (mode_ == Allocation::SharedCached) {
            if (registered_) r = cuMemHostUnregister(host_);
            // Do not release still-registered pages if unregister failed.
            if (r == CUDA_SUCCESS && host_ && !VirtualFree(host_, 0, MEM_RELEASE))
                std::cerr << "Warning: VirtualFree failed: " << GetLastError() << '\n';
        } else if (host_) {
            r = cuMemFreeHost(host_);
        }
        if (r != CUDA_SUCCESS) std::cerr << "Warning: CUDA buffer release returned " << r << '\n';
        buffer = nullptr;
        host_ = nullptr;
        registered_ = false;
    }
public:
    ProbeBuffer(size_t bytes, CUcontext ctx, Allocation mode = Allocation::Device)
        : MemcpyBuffer(bytes), ctx_(ctx), mode_(mode) {
        checkCuda(cuCtxSetCurrent(ctx_), "cuCtxSetCurrent(buffer)");
        CUdeviceptr ptr = 0;
        try {
            if (mode_ == Allocation::Device) {
                checkCuda(cuMemAlloc(&ptr, bytes), "cuMemAlloc(buffer)");
                buffer = reinterpret_cast<void*>(ptr);
                checkCuda(cuMemsetD8(ptr, 0x5a, bytes), "cuMemsetD8(buffer)");
                checkCuda(cuCtxSynchronize(), "cuCtxSynchronize(buffer)");
            } else {
                if (mode_ == Allocation::SharedCached) {
                    if (bytes % (2*MiB)) throw std::runtime_error("Registered buffer size must be 2 MiB aligned");
                    host_ = allocateAlignedHost(bytes);
                    std::cerr << "UMA: VirtualAlloc2 succeeded (" << bytes / MiB
                              << " MiB, 2 MiB aligned)\n";
                    // Commit/touch pages before registration. This is not a timed copy.
                    std::memset(host_, 0x5a, bytes);
                    std::cerr << "UMA: registering shared cached buffer via cuMemHostRegister\n";
                    checkCuda(cuMemHostRegister(host_, bytes, CU_MEMHOSTREGISTER_DEVICEMAP), "cuMemHostRegister");
                    registered_ = true;
                    std::cerr << "UMA: cuMemHostRegister succeeded\n";
                } else {
                    checkCuda(cuMemHostAlloc(&host_, bytes, CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc");
                    std::memset(host_, 0x5a, bytes);
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                checkCuda(cuMemHostGetDevicePointer(&ptr, host_, 0), "cuMemHostGetDevicePointer");
                buffer = reinterpret_cast<void*>(ptr);
            }
        } catch (...) { cleanup(); throw; }
    }
    ~ProbeBuffer() override { cleanup(); }
    ProbeBuffer(const ProbeBuffer&) = delete;
    int getBufferIdx() const override { return 0; }
    CUcontext getPrimaryCtx() const override { return ctx_; }
    std::string getBufferString() const override { return allocationName(mode_); }
    bool isDeviceMemory() const override { return mode_ == Allocation::Device; }
    void* hostPointer() const { return host_; }
};

// Reuse exactly the upstream measured kernels and verification. For mapped
// host buffers initialize their CPU VA with the identical upstream read/write
// pattern outside the timed interval. Avoid assuming HtoD/memset accept all
// registered host pointer variants. No CPU writes while a GPU kernel runs.
template<class Base>
class MappedReadInitiator final : public Base {
public:
    void memsetPattern(MemcpyDispatchInfo& info) const override {
        const auto* src = dynamic_cast<const ProbeBuffer*>(info.srcBuffers.at(0));
        if (info.srcBuffers.size() != 1 || !src || !src->hostPointer()) {
            Base::memsetPattern(info);
            return;
        }
        checkCuda(cuCtxSetCurrent(info.contexts.at(0)), "mapped read context");
        checkCuda(cuStreamSynchronize(info.streams.at(0)), "mapped read init sync");
        info.verificationBuffers.clear();
        info.verificationSizes.clear();
        auto* values = static_cast<uint4*>(src->hostPointer());
        for (size_t j = 0; j < src->getBufferSize()/sizeof(uint4); ++j) {
            const auto n = static_cast<unsigned int>(j);
            values[j] = uint4{n, n + 0x12345678u, n + 0xABCDEF01u, n + 0xDEADBEEFu};
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};
class MappedWriteInitiator final : public MemcpyInitiatorSMWriteOnly {
public:
    void memsetPattern(MemcpyDispatchInfo& info) const override {
        const auto* dst = dynamic_cast<const ProbeBuffer*>(info.dstBuffers.at(0));
        if (info.dstBuffers.size() != 1 || !dst || !dst->hostPointer()) {
            MemcpyInitiatorSMWriteOnly::memsetPattern(info);
            return;
        }
        checkCuda(cuCtxSetCurrent(info.contexts.at(0)), "mapped write context");
        checkCuda(cuStreamSynchronize(info.streams.at(0)), "mapped write init sync");
        std::memset(dst->hostPointer(), 0xff, dst->getBufferSize());
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
};

struct SystemMemory {
    U64 commit, limit, available, cudaFree;
};
// Windows-only snapshot: no CUDA context or memory query is needed.
SystemMemory hostMemory() {
    PERFORMANCE_INFORMATION p{};
    p.cb = sizeof(p);
    if (!GetPerformanceInfo(&p, sizeof(p))) throw std::runtime_error("GetPerformanceInfo failed");
    return {U64(p.CommitTotal) * p.PageSize, U64(p.CommitLimit) * p.PageSize,
            U64(p.PhysicalAvailable) * p.PageSize, 0};
}
SystemMemory systemMemory() {
    auto state = hostMemory();
    size_t freeBytes = 0, totalBytes = 0;
    checkCuda(cuMemGetInfo(&freeBytes, &totalBytes), "cuMemGetInfo");
    state.cudaFree = U64(freeBytes);
    return state;
}
std::string hostGuard(const SystemMemory& s, U64 next, unsigned pct) {
    if (s.limit == 0 || s.commit > s.limit) return "invalid_commit";
    if (next > s.limit - s.commit ||
        (static_cast<long double>(s.commit) + next) * 100 > static_cast<long double>(s.limit) * pct)
        return "commit_ceiling";
    if (s.limit - s.commit < reserve || next > s.limit - s.commit - reserve) return "commit_reserve";
    if (s.available < reserve || next > s.available - reserve) return "physical_reserve";
    return {};
}
std::string guard(const SystemMemory& s, U64 next, unsigned pct) {
    auto reason = hostGuard(s, next, pct);
    if (!reason.empty()) return reason;
    if (s.cudaFree < cudaReserve || next > s.cudaFree - cudaReserve) return "cuda_reserve";
    return {};
}
std::string budgetDetails(const SystemMemory& s, U64 next, unsigned pct, bool haveCuda = true) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << "commit_gib=" << double(s.commit)/GiB << ";limit_gib=" << double(s.limit)/GiB
        << ";commit_pct=" << (s.limit ? double(s.commit)*100/s.limit : 0)
        << ";ceiling_pct=" << pct << ";available_gib=" << double(s.available)/GiB
        << ";next_gib=" << double(next)/GiB
        << ";commit_ceiling_gap_gib="
        << (static_cast<double>(s.limit)*pct/100 - double(s.commit) - double(next))/GiB;
    if (haveCuda) out << ";cuda_free_gib=" << double(s.cudaFree)/GiB;
    else out << ";cuda_free=not_queried";
    return out.str();
}
void requireBudget(U64 next, unsigned pct) {
    const auto s = systemMemory();
    auto reason = guard(s, next, pct);
    if (!reason.empty()) throw std::runtime_error("Guard: " + reason + ";" + budgetDetails(s, next, pct));
}

struct Segments {
    U64 dedicated, shared;
    std::optional<U64> adapterDedicated, adapterShared;
};
uma::Evidence evidence(const Segments& before, const Segments& after, U64 bytes) {
    return uma::classify(before.dedicated, before.shared, after.dedicated, after.shared, bytes);
}
bool stablePair(const Segments& anchor, const Segments& now, U64 bytes) {
    return uma::stable(anchor.dedicated, anchor.shared, now.dedicated, now.shared, bytes);
}
class SegmentCounters {
    PDH_HQUERY query_ = nullptr;
    PDH_HCOUNTER dedicated_ = nullptr, shared_ = nullptr;
    PDH_HCOUNTER adapterDedicated_ = nullptr, adapterShared_ = nullptr;
    std::wstring prefix_, adapterPrefix_;
    static std::wstring lower(std::wstring s) {
        std::transform(s.begin(), s.end(), s.begin(), [](wchar_t c) {return static_cast<wchar_t>(std::towlower(c));});
        return s;
    }
    U64 value(PDH_HCOUNTER c, const std::wstring& prefix) const {
        DWORD bytes = 0, count = 0;
        PDH_STATUS r = PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE | PDH_FMT_NOSCALE | PDH_FMT_NOCAP100,
                                                    &bytes, &count, nullptr);
        if (r != PDH_MORE_DATA || bytes == 0) throw std::runtime_error("WDDM GPU counter array unavailable");
        for (int attempt = 0; attempt < 3; ++attempt) {
            // uint64_t storage provides alignment for native counter records.
            std::vector<U64> storage((bytes + sizeof(U64)-1) / sizeof(U64));
            auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(storage.data());
            r = PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE | PDH_FMT_NOSCALE | PDH_FMT_NOCAP100,
                                             &bytes, &count, items);
            if (r == PDH_MORE_DATA) continue;
            checkPdh(r, "PdhGetFormattedCounterArrayW");
            U64 total = 0;
            unsigned matches = 0;
            for (DWORD i = 0; i < count; ++i) {
                if (!items[i].szName || lower(items[i].szName).rfind(prefix, 0) != 0) continue;
                auto& v = items[i].FmtValue;
                if ((v.CStatus != PDH_CSTATUS_VALID_DATA && v.CStatus != PDH_CSTATUS_NEW_DATA) || v.largeValue < 0)
                    throw std::runtime_error("Invalid WDDM memory counter for current PID/LUID");
                total += static_cast<U64>(v.largeValue);
                ++matches;
            }
            if (!matches) throw std::runtime_error("No WDDM counter matched current PID and CUDA adapter LUID");
            return total;
        }
        throw std::runtime_error("WDDM counter array changed during collection");
    }
public:
    explicit SegmentCounters(CUdevice dev, bool adapterOnly = false) {
        char luid[8]{};
        unsigned int nodeMask = 0;
        checkCuda(cuDeviceGetLuid(luid, &nodeMask, dev), "cuDeviceGetLuid");
        std::uint32_t low = 0, high = 0;
        std::memcpy(&low, luid, 4);
        std::memcpy(&high, luid + 4, 4);
        std::wostringstream p;
        p << L"pid_" << GetCurrentProcessId() << L"_luid_0x" << std::hex << std::setfill(L'0')
          << std::setw(8) << high << L"_0x" << std::setw(8) << low << L"_phys_";
        prefix_ = lower(p.str());
        adapterPrefix_ = prefix_.substr(prefix_.find(L"luid_"));
        std::cerr << "WDDM process instance prefix: " << std::string(prefix_.begin(), prefix_.end()) << "*\n";
        checkPdh(PdhOpenQueryW(nullptr, 0, &query_), "PdhOpenQueryW");
        try {
            if (!adapterOnly) {
                checkPdh(PdhAddEnglishCounterW(query_, L"\\GPU Process Memory(*)\\Dedicated Usage", 0, &dedicated_), "Dedicated Usage");
                checkPdh(PdhAddEnglishCounterW(query_, L"\\GPU Process Memory(*)\\Shared Usage", 0, &shared_), "Shared Usage");
            }
            // Supplemental adapter counters; unavailable data must stay blank.
            if (PdhAddEnglishCounterW(query_, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &adapterDedicated_) != ERROR_SUCCESS)
                adapterDedicated_ = nullptr;
            if (PdhAddEnglishCounterW(query_, L"\\GPU Adapter Memory(*)\\Shared Usage", 0, &adapterShared_) != ERROR_SUCCESS)
                adapterShared_ = nullptr;
        } catch (...) { PdhCloseQuery(query_); query_ = nullptr; throw; }
    }
    ~SegmentCounters() { if (query_) PdhCloseQuery(query_); }
    SegmentCounters(const SegmentCounters&) = delete;
    // Optional aggregate adapter accounting before our PID has allocations.
    // Unknown process counters are never reported as observed zeros.
    Segments sampleAdapter() const {
        Segments result{0, 0, {}, {}};
        if (!adapterDedicated_ && !adapterShared_) return result;
        if (PdhCollectQueryData(query_) != ERROR_SUCCESS) return result;
        try { if (adapterDedicated_) result.adapterDedicated = value(adapterDedicated_, adapterPrefix_); } catch (...) {}
        try { if (adapterShared_) result.adapterShared = value(adapterShared_, adapterPrefix_); } catch (...) {}
        return result;
    }
    Segments sample() const {
        // Retry provider startup / delayed instance creation, but never substitute zero for missing data.
        int valid = 0;
        for (int retry = 0; retry < 6; ++retry) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            try {
                checkPdh(PdhCollectQueryData(query_), "PdhCollectQueryData");
                Segments result{value(dedicated_, prefix_), value(shared_, prefix_), {}, {}};
                if (++valid == 2) {
                    try { if (adapterDedicated_) result.adapterDedicated = value(adapterDedicated_, adapterPrefix_); } catch (...) {}
                    try { if (adapterShared_) result.adapterShared = value(adapterShared_, adapterPrefix_); } catch (...) {}
                    return result;
                }
            } catch (...) { valid = 0; if (retry == 5) throw; }
        }
        throw std::runtime_error("WDDM counters unavailable");
    }
};

std::string csvField(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += '"';
        out += (c == '\n' || c == '\r') ? ' ' : c;
    }
    return out + '"';
}


// Independent system-wide telemetry; this thread makes no CUDA calls.
long long unixMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
struct PageFiles {
    U64 sizePages = 0, usedPages = 0;
};
BOOL CALLBACK accumulatePageFile(LPVOID context, PENUM_PAGE_FILE_INFORMATION info, LPCWSTR) {
    auto& files = *static_cast<PageFiles*>(context);
    files.sizePages += U64(info->TotalSize);
    files.usedPages += U64(info->TotalInUse);
    return TRUE;
}

std::optional<U64> pagefileSizeBytes() {
    PageFiles files;
    SYSTEM_INFO sys{};
    GetSystemInfo(&sys);
    if (!sys.dwPageSize || !EnumPageFilesW(accumulatePageFile, &files)) return {};
    return files.sizePages * U64(sys.dwPageSize);
}

// Select a matching pair of names. Never intentionally overwrite either
// existing file. Concurrent processes normally get distinct PID suffixes.
bool pathOccupied(const std::string& path) {
    if (GetFileAttributesA(path.c_str()) != INVALID_FILE_ATTRIBUTES) return true;
    const DWORD error = GetLastError();
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return false;
    throw std::runtime_error("Cannot inspect output path: " + path + "; Win32=" + std::to_string(error));
}
std::string chooseCsvPath(const std::string& requested) {
    if (!pathOccupied(requested) && !pathOccupied(requested + ".paging.csv")) return requested;
    const auto slash = requested.find_last_of("/\\");
    const auto dot = requested.find_last_of('.');
    const bool hasExtension = dot != std::string::npos &&
                              (slash == std::string::npos || dot > slash);
    const std::string stem = hasExtension ? requested.substr(0, dot) : requested;
    const std::string ext = hasExtension ? requested.substr(dot) : ".csv";
    const std::string suffix = "-" + std::to_string(unixMs()) + "-" + std::to_string(GetCurrentProcessId());
    for (int i = 0; i < 100; ++i) {
        const std::string candidate = stem + suffix + (i ? "-" + std::to_string(i) : "") + ext;
        if (!pathOccupied(candidate) && !pathOccupied(candidate + ".paging.csv")) return candidate;
    }
    throw std::runtime_error("Unable to choose unused CSV pair");
}

class PagingSampler {
    std::ofstream csv_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread worker_;

    void collect() {
        struct Query {
            PDH_HQUERY handle = nullptr;
            ~Query() { if (handle) PdhCloseQuery(handle); }
        } query;
        struct Counter {
            const wchar_t* path;
            PDH_HCOUNTER handle = nullptr;
        };
        Counter counters[] = {
            {L"\\Memory\\Pages Input/sec"},
            {L"\\Memory\\Pages Output/sec"},
            {L"\\Memory\\Page Reads/sec"},
            {L"\\Memory\\Page Writes/sec"},
            {L"\\Memory\\Modified Page List Bytes"},
            {L"\\Paging File(_Total)\\% Usage"},
            {L"\\PhysicalDisk(_Total)\\Disk Read Bytes/sec"},
            {L"\\PhysicalDisk(_Total)\\Disk Write Bytes/sec"},
            {L"\\Processor(_Total)\\% Processor Time"}
        };
        if (PdhOpenQueryW(nullptr, 0, &query.handle) == ERROR_SUCCESS) {
            for (auto& c : counters)
                if (PdhAddEnglishCounterW(query.handle, c.path, 0, &c.handle) != ERROR_SUCCESS)
                    c.handle = nullptr;
        } else query.handle = nullptr;

        for (;;) {
            const auto timestamp = unixMs();
            PERFORMANCE_INFORMATION perf{};
            perf.cb = sizeof(perf);
            const bool havePerf = GetPerformanceInfo(&perf, sizeof(perf)) != FALSE;
            PageFiles pageFiles;
            const bool havePageFiles = EnumPageFilesW(accumulatePageFile, &pageFiles) != FALSE;
            const bool haveCounters = query.handle && PdhCollectQueryData(query.handle) == ERROR_SUCCESS;
            csv_ << timestamp << ',' << GetCurrentProcessId() << ',';
            if (havePerf) csv_ << U64(perf.CommitTotal) * perf.PageSize;
            csv_ << ',';
            if (havePerf) csv_ << U64(perf.CommitLimit) * perf.PageSize;
            csv_ << ',';
            if (havePerf) csv_ << U64(perf.PhysicalAvailable) * perf.PageSize;
            csv_ << ',';
            if (havePerf && havePageFiles) csv_ << pageFiles.sizePages * perf.PageSize;
            csv_ << ',';
            if (havePerf && havePageFiles) csv_ << pageFiles.usedPages * perf.PageSize;
            for (const auto& c : counters) {
                csv_ << ',';
                PDH_FMT_COUNTERVALUE value{};
                if (haveCounters && c.handle &&
                    PdhGetFormattedCounterValue(c.handle, PDH_FMT_DOUBLE, nullptr, &value) == ERROR_SUCCESS &&
                    (value.CStatus == PDH_CSTATUS_VALID_DATA || value.CStatus == PDH_CSTATUS_NEW_DATA) &&
                    std::isfinite(value.doubleValue) && value.doubleValue >= 0)
                    csv_ << value.doubleValue;
            }
            csv_ << '\n';
            csv_.flush();
            if (!csv_) throw std::runtime_error("Paging CSV write failed");
            std::unique_lock<std::mutex> lock(mutex_);
            if (cv_.wait_for(lock, std::chrono::seconds(1), [this] { return stop_; })) break;
        }
    }
public:
    explicit PagingSampler(const std::string& path) {
        if (pathOccupied(path)) throw std::runtime_error("Refusing to overwrite paging CSV: " + path);
        csv_.open(path);
        if (!csv_) throw std::runtime_error("Cannot open paging CSV: " + path);
        csv_.imbue(std::locale::classic());
        csv_ << std::setprecision(12);
        csv_ << "unix_ms,pid,commit_bytes,commit_limit_bytes,available_bytes,pagefile_size_bytes,pagefile_used_bytes,pages_input_per_s,pages_output_per_s,page_reads_per_s,page_writes_per_s,modified_page_list_bytes,pagefile_usage_pct,disk_read_bytes_per_s,disk_write_bytes_per_s,cpu_util_pct\n";
        csv_.flush();
        if (!csv_) throw std::runtime_error("Cannot write paging CSV header");
        // Synchronous first snapshot, so immediate guard rejection cannot leave
        // a header-only file. PDH rate fields are intentionally unavailable here.
        PERFORMANCE_INFORMATION perf{};
        perf.cb = sizeof(perf);
        PageFiles pageFiles;
        const bool havePerf = GetPerformanceInfo(&perf, sizeof(perf)) != FALSE;
        const bool havePageFiles = EnumPageFilesW(accumulatePageFile, &pageFiles) != FALSE;
        csv_ << unixMs() << ',' << GetCurrentProcessId() << ',';
        if (havePerf) csv_ << U64(perf.CommitTotal) * perf.PageSize;
        csv_ << ',';
        if (havePerf) csv_ << U64(perf.CommitLimit) * perf.PageSize;
        csv_ << ',';
        if (havePerf) csv_ << U64(perf.PhysicalAvailable) * perf.PageSize;
        csv_ << ',';
        if (havePerf && havePageFiles) csv_ << pageFiles.sizePages * perf.PageSize;
        csv_ << ',';
        if (havePerf && havePageFiles) csv_ << pageFiles.usedPages * perf.PageSize;
        for (int i = 0; i < 9; ++i) csv_ << ',';
        csv_ << '\n';
        csv_.flush();
        if (!csv_) throw std::runtime_error("Cannot write initial paging snapshot");
        worker_ = std::thread([this] {
            try { collect(); }
            catch (const std::exception& e) { std::cerr << "Paging telemetry stopped: " << e.what() << '\n'; }
            catch (...) { std::cerr << "Paging telemetry stopped: unknown error\n"; }
        });
    }
    ~PagingSampler() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }
    PagingSampler(const PagingSampler&) = delete;
};


// No explicit CUDA allocation or kernel preload in this gate. CUDA driver
// enumeration and NVML initialization have already occurred in main.
constexpr int startupWaitSeconds = 180;
constexpr int startupStableSamples = 3;
bool waitForStartup(std::ofstream& csv, CUdevice dev, U64 required,
                    unsigned pct, bool allowWait,
                    std::chrono::steady_clock::time_point runStart) {
    std::unique_ptr<SegmentCounters> adapter;
    try { adapter = std::make_unique<SegmentCounters>(dev, true); }
    catch (const std::exception& e) {
        std::cerr << "Optional startup adapter telemetry unavailable: " << e.what() << '\n';
    }
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(allowWait ? startupWaitSeconds : 0);
    const auto initial = hostMemory();
    const auto initialPagefile = pagefileSizeBytes();
    int stable = 0, polls = 0;
    for (;;) {
        const auto seg = adapter ? adapter->sampleAdapter() : Segments{0, 0, {}, {}};
        const auto state = hostMemory();
        const auto pagefile = pagefileSizeBytes();
        const auto reason = hostGuard(state, required, pct);
        stable = reason.empty() ? stable+1 : 0;
        const bool ready = stable >= (allowWait ? startupStableSamples : 1);
        const bool timedOut = !ready && std::chrono::steady_clock::now() >= deadline;
        const char* phase = ready ? "startup_ready" : timedOut ?
            (allowWait ? "startup_wait_timeout" : "startup_guard_blocked") :
            "startup_waiting";
        std::ostringstream note;
        note << budgetDetails(state, required, pct, false)
             << ";reason=" << (reason.empty() ? "stabilizing" : reason)
             << ";stable_samples=" << stable
             << ";pagefile_size_mib=";
        if (pagefile) note << *pagefile/MiB; else note << "unavailable";
        if (initialPagefile && pagefile)
            note << ";pagefile_growth_mib=" << (double(*pagefile)-double(*initialPagefile))/MiB;
        note << ";commit_limit_growth_mib=" << (double(state.limit)-double(initial.limit))/MiB
             << ";allocation_performed=0";
        if (initialPagefile && pagefile && *pagefile > *initialPagefile && state.limit > initial.limit)
            note << ";pagefile_growth_observed=1";
        // Same 21-column main CSV. Leave PID segments, CUDA free and bandwidth
        // blank because the benchmark hasn't allocated its test buffers.
        std::vector<std::string> cells(21);
        cells[0] = std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now()-runStart).count());
        cells[1] = std::to_string(GetCurrentProcessId());
        cells[2] = phase;
        cells[3] = "0";
        cells[4] = "0";
        cells[10] = std::to_string(state.commit);
        cells[11] = std::to_string(state.limit);
        cells[12] = std::to_string(state.available);
        cells[14] = csvField(note.str());
        if (seg.adapterDedicated) cells[15] = std::to_string(*seg.adapterDedicated);
        if (seg.adapterShared) cells[16] = std::to_string(*seg.adapterShared);
        cells[20] = std::to_string(unixMs());
        for (size_t i = 0; i < cells.size(); ++i) {
            if (i) csv << ',';
            csv << cells[i];
        }
        csv << '\n';
        csv.flush();
        if (!csv) throw std::runtime_error("Startup CSV write failed");
        if (ready || timedOut || polls % 5 == 0) {
            std::cerr << phase << " " << note.str();
            if (seg.adapterDedicated) std::cerr << ";adapter_dedicated_gib=" << double(*seg.adapterDedicated)/GiB;
            if (seg.adapterShared) std::cerr << ";adapter_shared_gib=" << double(*seg.adapterShared)/GiB;
            std::cerr << '\n';
        }
        if (ready) return true;
        if (timedOut) return false;
        ++polls;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}

struct Recorder {
    std::ofstream& csv;
    SegmentCounters& counters;
    nvmlDevice_t nvml = nullptr;
    void attachTelemetry(CUdevice dev) {
        char pci[64]{};
        if (cuDeviceGetPCIBusId(pci, sizeof(pci), dev) == CUDA_SUCCESS &&
            nvmlDeviceGetHandleByPciBusId(pci, &nvml) != NVML_SUCCESS) nvml = nullptr;
    }
    std::optional<U64> reportedMemoryTotal() const {
        nvmlMemory_t m{};
        if (nvml && nvmlDeviceGetMemoryInfo(nvml, &m) == NVML_SUCCESS && m.total)
            return U64(m.total);
        return {};
    }
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    Segments row(const char* phase, U64 pressure, U64 bytes, const char* metric = "",
                 double bw = -1, double cv = -1, const std::string& note = "") {
        auto seg = counters.sample();
        auto s = systemMemory();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count();
        csv << ms << ',' << GetCurrentProcessId() << ',' << phase << ',' << pressure/MiB << ',' << bytes << ',' << metric << ',';
        if (bw >= 0) csv << bw;
        csv << ',';
        if (cv >= 0) csv << cv;
        csv << ',' << seg.dedicated << ',' << seg.shared << ',' << s.commit << ',' << s.limit << ',' << s.available << ',' << s.cudaFree << ',' << csvField(note);
        csv << ',';
        if (seg.adapterDedicated) csv << *seg.adapterDedicated;
        csv << ',';
        if (seg.adapterShared) csv << *seg.adapterShared;
        nvmlUtilization_t util{};
        unsigned int clock = 0, power = 0;
        csv << ',';
        if (nvml && nvmlDeviceGetUtilizationRates(nvml, &util) == NVML_SUCCESS) csv << util.gpu;
        csv << ',';
        if (nvml && nvmlDeviceGetClockInfo(nvml, NVML_CLOCK_SM, &clock) == NVML_SUCCESS) csv << clock;
        csv << ',';
        if (nvml && nvmlDeviceGetPowerUsage(nvml, &power) == NVML_SUCCESS) csv << power;
        csv << ',' << unixMs() << '\n';
        csv.flush();
        if (!csv) throw std::runtime_error("CSV write failed");
        std::cerr << phase << " " << metric << " pressure=" << pressure/MiB << " MiB dedicated=" << double(seg.dedicated)/GiB
                  << " shared=" << double(seg.shared)/GiB << " commit=" << double(s.commit)*100/s.limit << "%";
        if (seg.adapterDedicated) std::cerr << " adapter_dedicated=" << double(*seg.adapterDedicated)/GiB << " GiB";
        if (seg.adapterShared) std::cerr << " adapter_shared=" << double(*seg.adapterShared)/GiB << " GiB";
        if (bw >= 0) std::cerr << " bandwidth=" << bw << " GB/s";
        if (!note.empty()) std::cerr << " " << note;
        std::cerr << '\n';
        return seg;
    }
};



// Live probe uses a separate absolute-budget policy. No allocation pressure
// or percentage ceiling. Reserves are intentionally smaller than stress mode.
constexpr U64 liveCommitReserve = 512*MiB;
constexpr U64 livePhysicalReserve = GiB;
constexpr U64 liveCudaReserve = 256*MiB;
constexpr U64 liveInitAllowance = 256*MiB;
constexpr U64 liveScratch = 2*MiB;
std::string liveGuard(const SystemMemory& s, U64 next, bool cudaKnown) {
    if (!s.limit || s.commit > s.limit) return "invalid_commit";
    if (s.limit-s.commit < liveCommitReserve || next > s.limit-s.commit-liveCommitReserve)
        return "live_commit_reserve";
    if (s.available < livePhysicalReserve || next > s.available-livePhysicalReserve)
        return "live_physical_reserve";
    if (cudaKnown && (s.cudaFree < liveCudaReserve || next > s.cudaFree-liveCudaReserve))
        return "live_cuda_reserve";
    return {};
}
void liveCheck(U64 next, bool cudaKnown) {
    const auto s = cudaKnown ? systemMemory() : hostMemory();
    auto reason = liveGuard(s,next,cudaKnown);
    if (!reason.empty()) throw std::runtime_error(reason+";"+budgetDetails(s,next,100,cudaKnown)+
        ";live_commit_reserve_mib=512;live_physical_reserve_mib=1024;live_cuda_reserve_mib=256");
}
int runLiveProbe(std::ofstream& csv, CUdevice dev, U64 size,
                 std::chrono::steady_clock::time_point start) {
    std::cerr << "UMA v2.8 live probe: high-pressure diagnostic; no filler, no full kernel preload, "
                 "no percentage ceiling. Other applications may stall. Results include background load.\n";
    liveCheck(size+liveScratch+liveInitAllowance,false);
    PrimaryContext primary(dev);
    liveCheck(size+liveScratch+liveInitAllowance,true);
    ProbeBuffer scratch(liveScratch,primary.ctx);
    liveCheck(size+liveInitAllowance,true);
    // Warm the two small kernels without allocating another test buffer.
    umaLiveBandwidth(reinterpret_cast<void*>(scratch.getBuffer()+MiB),
                     reinterpret_cast<void*>(scratch.getBuffer()),MiB,false,1);
    umaLiveBandwidth(reinterpret_cast<void*>(scratch.getBuffer()+MiB),
                     reinterpret_cast<void*>(scratch.getBuffer()),MiB,true,1);
    liveCheck(size,true);
    SegmentCounters counters(dev);
    Recorder log{csv,counters};
    log.start=start;
    log.attachTelemetry(dev);
    const auto before=log.row("live_before_alloc",0,size);
    liveCheck(size+liveInitAllowance,true);
    auto buffer=std::make_unique<ProbeBuffer>(size,primary.ctx);
    liveCheck(liveInitAllowance,true);
    const auto after=log.row("live_after_alloc",0,size);
    const auto placement=evidence(before,after,size);
    const std::string label=uma::name(placement);
    log.row("live_allocation_evidence",0,size,"",-1,-1,label);
    // Mixed/unclassified placement is still useful as a live diagnostic;
    // never label it a dedicated/shared comparison.
    bool stable=true;
    for(int round=0;round<2;++round) {
        for(int k=0;k<2;++k) {
            const bool write=(round==0?k==1:k==0);
            const char* metric=write?"live_sm_write":"live_sm_read";
            const auto pre=log.row("live_measure_before",0,size,metric,-1,-1,label);
            if (!stablePair(after,pre,size)) stable=false;
            liveCheck(liveInitAllowance,true);
            const double bw=umaLiveBandwidth(reinterpret_cast<void*>(buffer->getBuffer()),
                                            reinterpret_cast<void*>(scratch.getBuffer()),
                                            static_cast<size_t>(size),write,gSettings.averageLoopCount);
            liveCheck(0,true);
            const auto post=log.row("live_measure_after",0,size,metric,bw,-1,
                  label+";round="+std::to_string(round+1)+";separate_live_kernel;gpu_event_median");
            if (!stablePair(after,post,size)) stable=false;
        }
    }
    const auto beforeRelease=log.row("live_before_release",0,size);
    buffer.reset();
    const auto afterRelease=log.row("live_after_release",0,size);
    const auto released=evidence(afterRelease,beforeRelease,size);
    const bool classified=placement==uma::Evidence::DedicatedDominant || placement==uma::Evidence::SharedDominant;
    const bool verified=classified && stable && released==placement;
    log.row(verified?"live_complete":"live_unclassified_or_drift",0,size,"",-1,-1,
        label+";release="+uma::name(released)+";aggregate_evidence_not_pointer_residency");
    return verified?0:2;
}

// Aggregate adapter minus current-process change, not per-PID attribution.
// Treat sudden large growth as interference; do not chase a moving target.
bool externalGrowth(const Segments& previous, const Segments& now) {
    if (!previous.adapterDedicated || !previous.adapterShared ||
        !now.adapterDedicated || !now.adapterShared) return false;
    const double oldExternal = double(*previous.adapterDedicated) + double(*previous.adapterShared)
                             - double(previous.dedicated) - double(previous.shared);
    const double newExternal = double(*now.adapterDedicated) + double(*now.adapterShared)
                             - double(now.dedicated) - double(now.shared);
    return newExternal - oldExternal >= double(2*GiB);
}

// Stage 1 only: no TMA warmup, no timed operation, no host-memory filler.
// Verify actual pagefile capacity AND commit limit grew before claiming growth.
// Keep the same explicit cap and safety reserves. Release before stage 2.
struct GrowthResult {
    bool grown = false;
    bool spilloverEvidence = false;
};
GrowthResult growCommitCapacity(Recorder& log, CUcontext ctx, U64 cap) {
    const auto initial = systemMemory();
    const auto initialPagefile = pagefileSizeBytes();
    if (!initialPagefile || !*initialPagefile) {
        log.row("pagefile_growth_stopped", 0, 0, "", -1, -1, "pagefile_size_unavailable_or_zero");
        return {};
    }
    auto previous = log.row("pagefile_growth_begin", 0, 0, "", -1, -1,
        "initial_pagefile_mib=" + std::to_string(*initialPagefile/MiB) + ";" +
        budgetDetails(initial, 0, growthCeilingPct));
    const auto baseline = previous;
    U64 sharedEvidenceBytes = 0, sharedStreak = 0, longestStreak = 0;
    U64 firstSharedPressure = 0;
    std::optional<U64> firstSharedAdapterDedicated;
    std::vector<std::unique_ptr<ProbeBuffer>> filler;
    U64 held = 0;
    int waits = 0;
    bool grown = false;
    std::string stop = "requested_cap";
    auto observeGrowth = [&](const SystemMemory& state) -> bool {
        auto currentPagefile = pagefileSizeBytes();
        if (!currentPagefile) throw std::runtime_error("Pagefile size telemetry unavailable during growth");
        if (state.limit > initial.limit && *currentPagefile > *initialPagefile) {
            log.row("pagefile_growth_confirmed", held, 0, "", -1, -1,
                "pagefile_before_mib=" + std::to_string(*initialPagefile/MiB) +
                ";pagefile_after_mib=" + std::to_string(*currentPagefile/MiB) +
                ";limit_before_mib=" + std::to_string(initial.limit/MiB) +
                ";limit_after_mib=" + std::to_string(state.limit/MiB));
            return true;
        }
        return false;
    };
    for (;;) {
        auto state = systemMemory();
        auto reason = guard(state, 0, growthCeilingPct);
        if (!reason.empty()) { stop = reason + ";" + budgetDetails(state, 0, growthCeilingPct); break; }
        if (observeGrowth(state)) { grown = true; stop = "confirmed"; break; }
        if (atLeastCommitBps(state.commit, state.limit, growthTargetBps)) {
            if (waits >= maxGrowthWaits) { stop = "pagefile_growth_wait_cap"; break; }
            ++waits;
            log.row("pagefile_growth_wait", held, 0, "", -1, -1, "attempt=" + std::to_string(waits));
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(growthWaitSeconds);
            bool resume = false, interrupted = false;
            while (std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                state = systemMemory();
                reason = guard(state, 0, growthCeilingPct);
                if (!reason.empty()) {
                    stop = reason + ";" + budgetDetails(state, 0, growthCeilingPct);
                    interrupted = true; break;
                }
                const auto now = log.row("pagefile_growth_poll", held, 0);
                if (externalGrowth(previous, now)) {
                    stop = "external_gpu_accounting_jump"; interrupted = true; break;
                }
                previous = now;
                if (observeGrowth(state)) { grown = true; stop = "confirmed"; break; }
                if (!atLeastCommitBps(state.commit, state.limit, growthResumeBps)) {
                    if (waits < maxGrowthWaits) resume = true;
                    else stop = "pagefile_growth_wait_cap";
                    interrupted = true; break;
                }
            }
            if (grown) break;
            if (resume) {
                log.row("pagefile_growth_resume_pressure", held, 0);
                continue;
            }
            if (!interrupted) stop = "pagefile_growth_timeout";
            break;
        }
        if (held >= cap) break;
        U64 step = atLeastCommitBps(state.commit, state.limit, 8800) ? 64*MiB : 256*MiB;
        U64 chunk = (std::min)(step, cap-held);
        reason = guard(state, chunk + margin, growthCeilingPct);
        while (!reason.empty() && chunk > 64*MiB) {
            chunk = (std::min)(64*MiB, cap-held);
            reason = guard(state, chunk + margin, growthCeilingPct);
        }
        if (!reason.empty()) { stop = reason + ";" + budgetDetails(state, chunk + margin, growthCeilingPct); break; }
        // Fresh before snapshot: don't attribute background drift during a
        // growth wait or between iterations to the next allocation.
        const auto beforeChunk = log.row("pagefile_growth_before_alloc", held, chunk);
        if (externalGrowth(previous, beforeChunk)) { stop = "external_gpu_accounting_jump"; break; }
        const auto fresh = systemMemory();
        reason = guard(fresh, chunk + margin, growthCeilingPct);
        if (!reason.empty()) { stop = reason + ";" + budgetDetails(fresh, chunk + margin, growthCeilingPct); break; }
        try { filler.push_back(std::make_unique<ProbeBuffer>(chunk, ctx)); }
        catch (const std::exception& e) { stop = std::string("allocation_failed;") + e.what(); break; }
        held += chunk;
        const auto after = systemMemory();
        reason = guard(after, 0, growthCeilingPct);
        if (!reason.empty()) { stop = reason + ";" + budgetDetails(after, 0, growthCeilingPct); break; }
        const auto now = log.row("pagefile_growth_pressure", held, chunk);
        if (externalGrowth(beforeChunk, now)) { stop = "external_gpu_accounting_jump"; break; }
        if (evidence(beforeChunk, now, chunk) == uma::Evidence::SharedDominant) {
            sharedEvidenceBytes += chunk;
            ++sharedStreak;
            longestStreak = (std::max)(longestStreak, sharedStreak);
            if (!firstSharedPressure) {
                firstSharedPressure = held;
                firstSharedAdapterDedicated = now.adapterDedicated;
                log.row("growth_first_shared_dominant", held, chunk, "", -1, -1,
                        "aggregate_allocation_delta");
            }
        } else {
            sharedStreak = 0;
        }
        previous = now;
    }
    const auto beforeRelease = log.row(grown ? "pagefile_growth_finished" : "pagefile_growth_stopped",
                                       held, 0, "", -1, -1, stop);
    filler.clear();
    const auto afterRelease = log.row("pagefile_growth_released", 0, 0, "", -1, -1,
        budgetDetails(systemMemory(), 0, 85));
    const double sharedRelease = double(beforeRelease.shared) - double(afterRelease.shared);
    const double tolerance = double(sharedEvidenceBytes) * 0.10;
    const bool releaseConsistent = sharedEvidenceBytes &&
        std::abs(sharedRelease - double(sharedEvidenceBytes)) <= tolerance &&
        std::abs(double(afterRelease.shared) - double(baseline.shared)) <= tolerance;
    const bool observed = longestStreak >= 2 && releaseConsistent;
    std::ostringstream result;
    result << "shared_dominant_alloc_mib=" << sharedEvidenceBytes/MiB
           << ";max_consecutive=" << longestStreak
           << ";first_shared_pressure_mib=" << firstSharedPressure/MiB
           << ";shared_release_mib=" << sharedRelease/MiB
           << ";release_consistent=" << (releaseConsistent ? 1 : 0)
           << ";pagefile_grown=" << (grown ? 1 : 0)
           << ";bandwidth_measured=0";
    if (firstSharedAdapterDedicated)
        result << ";first_shared_adapter_dedicated_mib=" << *firstSharedAdapterDedicated/MiB;
    log.row(observed ? "growth_spillover_observed" :
            sharedEvidenceBytes ? "growth_spillover_candidate" : "growth_spillover_not_observed",
            0, 0, "", -1, -1, result.str());
    return {grown, observed};
}


// Fixed, touched host buffers stay allocated for both idle and loaded rounds.
// Copy traffic is logical bytes (source read + destination write), not a
// hardware DRAM counter; cache/write-allocate effects are not measured here.
class CpuCopyLoad {
    struct Buffers {
        std::vector<unsigned char> a, b;
        Buffers() : a(static_cast<size_t>(cpuCopyBufferBytes), 0x35),
                    b(static_cast<size_t>(cpuCopyBufferBytes), 0xa7) {}
    };
    std::vector<Buffers> buffers_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{true};
    std::atomic<unsigned> ready_{0};
    std::atomic<U64> bytes_{0};
public:
    explicit CpuCopyLoad(unsigned count) {
        buffers_.reserve(count);
        workers_.reserve(count);
        for (unsigned i = 0; i < count; ++i) buffers_.emplace_back();
    }
    ~CpuCopyLoad() { stop(); }
    CpuCopyLoad(const CpuCopyLoad&) = delete;
    unsigned count() const { return static_cast<unsigned>(buffers_.size()); }
    U64 bytes() const { return bytes_.load(std::memory_order_relaxed); }
    void stop() noexcept {
        stop_.store(true, std::memory_order_relaxed);
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }
    void start() {
        stop();
        bytes_.store(0, std::memory_order_relaxed);
        ready_.store(0, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        try {
            for (auto& buffers : buffers_) {
                auto* pair = &buffers;
                workers_.emplace_back([this, pair] {
                    auto* src = pair->a.data();
                    auto* dst = pair->b.data();
                    // Volatile function pointer prevents eliding repeated copies.
                    using Copy = void* (*)(void*, const void*, size_t);
                    Copy volatile copy = &std::memcpy;
                    bool announced = false;
                    while (!stop_.load(std::memory_order_relaxed)) {
                        for (U64 off = 0; off < cpuCopyBufferBytes; off += cpuCopyChunkBytes) {
                            if (stop_.load(std::memory_order_relaxed)) return;
                            copy(dst + off, src + off, static_cast<size_t>(cpuCopyChunkBytes));
                            bytes_.fetch_add(2*cpuCopyChunkBytes, std::memory_order_relaxed);
                        }
                        std::swap(src, dst);
                        if (!announced) {
                            ready_.fetch_add(1, std::memory_order_release);
                            announced = true;
                        }
                    }
                });
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (ready_.load(std::memory_order_acquire) != count()) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("CPU copy workers did not complete initial passes");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } catch (...) { stop(); throw; }
    }
};
struct CopyWindow {
    U64 logicalBytes = 0;
    double seconds = 0;
};

struct MeasurementSegments { Segments before, after; };
MeasurementSegments measure(Recorder& log, const char* phase, U64 pressure, ProbeBuffer& b, ProbeBuffer& scratch,
             unsigned pct, int metric, CpuCopyLoad* load = nullptr) {
    const char* name = metric == 0 ? "sm_read" : metric == 1 ? "tma_read" : "sm_write";
    auto before = log.row(phase, pressure, b.getBufferSize(), name, -1, -1, "before");
    // Upstream device read initialization allocates a full-size pinned staging buffer.
    requireBudget(b.getBufferSize() + margin, pct);
    std::unique_ptr<MemcpyInitiator> initiator;
    if (b.hostPointer()) {
        if (metric == 0) initiator = std::make_unique<MappedReadInitiator<MemcpyInitiatorSMReadOnly>>();
        else if (metric == 1) initiator = std::make_unique<MappedReadInitiator<MemcpyInitiatorTMAReadOnly>>();
        else initiator = std::make_unique<MappedWriteInitiator>();
    } else {
        if (metric == 0) initiator = std::make_unique<MemcpyInitiatorSMReadOnly>();
        else if (metric == 1) initiator = std::make_unique<MemcpyInitiatorTMAReadOnly>();
        else initiator = std::make_unique<MemcpyInitiatorSMWriteOnly>();
    }
    double bw = -1, cv = -1;
    CopyWindow copyWindow;
    {
        // Upstream MemcpyOperation owns the initiator and computes median GB/s.
        MemcpyOperation op(gSettings.loopCount, initiator.release());
        if (load) load->start();
        try {
            requireBudget(b.getBufferSize() + margin, pct);
            const auto begin = std::chrono::steady_clock::now();
            const U64 bytesBefore = load ? load->bytes() : 0;
            bw = metric == 2 ? op.doMemcpy(scratch, b) : op.doMemcpy(b, scratch);
            const U64 bytesAfter = load ? load->bytes() : 0;
            copyWindow.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
            copyWindow.logicalBytes = bytesAfter - bytesBefore;
            if (load) load->stop();
            cv = op.worstCoefficientOfVariation();
        } catch (...) { if (load) load->stop(); throw; }
    }
    auto reason = guard(systemMemory(), 0, pct);
    if (!std::isfinite(bw) || bw <= 0) throw std::runtime_error("Invalid upstream bandwidth result");
    std::string note = reason.empty() ? "after" : "guard_" + reason;
    if (load) {
        std::ostringstream copyNote;
        copyNote << ";cpu_copy_threads=" << load->count()
                 << ";cpu_copy_logical_bytes=" << copyWindow.logicalBytes
                 << ";operation_wall_seconds=" << copyWindow.seconds
                 << ";cpu_copy_logical_gbs="
                 << (copyWindow.seconds > 0 ? double(copyWindow.logicalBytes)/copyWindow.seconds/1e9 : 0)
                 << ";cpu_copy_payload_gbs="
                 << (copyWindow.seconds > 0 ? double(copyWindow.logicalBytes)/copyWindow.seconds/2e9 : 0);
        note += copyNote.str();
    }
    auto after = log.row(phase, pressure, b.getBufferSize(), name, bw, cv, note);
    if (!reason.empty()) throw std::runtime_error("Guard after measurement: " + reason);
    requireBudget(0, pct);
    return {before, after};
}
}

int runUmaCompare(const std::string& requestedCsvPath, U64 bufferMiB, U64 pressureMiB, std::uint32_t pct, bool direct, bool directTma, bool growPagefile, std::uint32_t cpuThreads, bool liveProbe, void (*prepareKernels)()) {
    // Hard caps: no default pressure; explicit user cap, small chunks and no policy escalation.
    if (bufferMiB < 64 || bufferMiB > 1024 || pressureMiB > 65536 || !validCommitCeiling(pct, pressureMiB, direct, growPagefile) ||
        gSettings.averageLoopCount < 1 || gSettings.averageLoopCount > 10 ||
        gSettings.loopCount < 1 || gSettings.loopCount > 32 || gSettings.skipVerification || gSettings.useMean) {
        std::cerr << "UMA: buffer 64..1024 MiB; pressure 0..65536 MiB; commit 60..85% normally, 86..92% only for explicit spillover pressure without pagefile-growth mode; samples 1..10; loops 1..32; verification and median required.\n";
        return 1;
    }
    if ((direct && (bufferMiB % 2 || pressureMiB != 0)) || (directTma && !direct)) {
        std::cerr << "UMA direct mode requires even MiB, zero pressure, and --uma-direct for TMA.\n";
        return 1;
    }
    if (growPagefile && (direct || !pressureMiB || pct != 85)) {
        std::cerr << "Pagefile-growth mode requires explicit nonzero pressure, commit limit 85, and no direct mode.\n";
        return 1;
    }
    if (cpuThreads > maxCpuCopyThreads ||
        (cpuThreads && (pressureMiB || direct || directTma || growPagefile || pct > normalCeilingPct))) {
        std::cerr << "CPU contention requires 1..8 workers, no pressure/direct/growth and commit <=85.\n";
        return 1;
    }
    if (liveProbe && (bufferMiB > 256 || pressureMiB || cpuThreads || direct || directTma || growPagefile)) {
        std::cerr << "Live probe requires 64..256 MiB and no other UMA modes or filler.\n";
        return 1;
    }
    if (deviceCount != 1 || gSettings.bounceBufferConfComputeEnabled) {
        std::cerr << "UMA requires a single CUDA device without encrypted bounce buffers.\n";
        return 1;
    }
    std::string csvPath;
    try { csvPath = chooseCsvPath(requestedCsvPath); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    std::cerr << "UMA CSV: " << csvPath << "\nPaging CSV: " << csvPath << ".paging.csv\n";
    if (pathOccupied(csvPath) || pathOccupied(csvPath + ".paging.csv")) {
        std::cerr << "CSV pair appeared after name selection; retry.\n";
        return 1;
    }
    std::ofstream csv(csvPath);
    if (!csv) { std::cerr << "Cannot open CSV: " << csvPath << '\n'; return 1; }
    csv.imbue(std::locale::classic());
    csv << std::setprecision(12);
    csv << "elapsed_ms,pid,phase,pressure_mib,buffer_bytes,metric,bandwidth_gbs,cv,dedicated_bytes,shared_bytes,commit_bytes,commit_limit_bytes,available_bytes,cuda_free_bytes,note,adapter_dedicated_bytes,adapter_shared_bytes,gpu_util_pct,sm_clock_mhz,gpu_power_mw,unix_ms\n";
    csv.flush();
    try {
        CUdevice dev;
        checkCuda(cuDeviceGet(&dev, 0), "cuDeviceGet");
        char name[256]{};
        checkCuda(cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
        if (std::string(name).find("RTX Spark") == std::string::npos)
            throw std::runtime_error("Experimental mode is restricted to RTX Spark");
        const auto runStart = std::chrono::steady_clock::now();
        PagingSampler paging(csvPath + ".paging.csv");
        const U64 size = bufferMiB * MiB;
        if (liveProbe) return runLiveProbe(csv,dev,size,runStart);
        const unsigned startupPct = growPagefile ? growthCeilingPct : pct;
        const bool allowWait = growPagefile || pct > normalCeilingPct;
        // Reserve the known warm-up/staging costs before the runtime loads
        // kernels. Growth mode may start its separate untimed stage earlier.
        const U64 startupRequired = growPagefile ? margin + 4*MiB :
            2*size + margin + 1664*MiB + 4*MiB + cpuCopyFootprint(cpuThreads);
        if (!waitForStartup(csv, dev, startupRequired, startupPct, allowWait, runStart)) {
            std::cerr << "UMA startup blocked; no benchmark buffers allocated. CSV: " << csvPath << '\n';
            return 2;
        }
        // Recheck Windows immediately before kernel loading; the full CUDA
        // guard still runs after primary-context acquisition.
        const auto beforePrepare = hostMemory();
        const auto startupReason = hostGuard(beforePrepare, startupRequired, startupPct);
        if (!startupReason.empty())
            throw std::runtime_error("Startup changed before kernel preload: " + startupReason + ";" +
                                     budgetDetails(beforePrepare, startupRequired, startupPct, false));
        if (!prepareKernels) throw std::runtime_error("Missing kernel preparation callback");
        prepareKernels();
        PrimaryContext primary(dev);
        requireBudget((growPagefile ? margin : 2*size + margin) + 4*MiB,
                      growPagefile ? growthCeilingPct : pct);
        // Keep a tiny scratch/context allocation alive so process counters exist before A.
        ProbeBuffer scratch(4*MiB, primary.ctx);
        SegmentCounters counters(dev);
        Recorder log{csv, counters};
        log.start = runStart;
        log.attachTelemetry(dev);
        const auto preflight = systemMemory();
        if (pct > normalCeilingPct) {
            log.row("high_commit_diagnostic", 0, size, "", -1, -1,
                "explicit_spillover_diagnostic;ceiling_pct=" + std::to_string(pct) +
                ";commit_and_physical_reserve_mib=8192;cuda_reserve_mib=2048");
            std::cerr << "WARNING: explicit high-commit spillover diagnostic; other applications may stall or fail allocations. No OS/pagefile settings changed.\n";
        }
        const auto startSegments = log.row("preflight", 0, size, "", -1, -1,
            budgetDetails(preflight, 2*size + margin + 1664*MiB, pct));
        if (growPagefile) {
            const U64 warmupReserve = 1664*MiB;
            const auto total = log.reportedMemoryTotal();
            const U64 normalCeiling = U64(static_cast<long double>(preflight.limit)*pct/100);
            const U64 initialCommitBudget = normalCeiling > preflight.commit ? normalCeiling-preflight.commit : 0;
            const U64 gap = total && startSegments.adapterDedicated && *total > *startSegments.adapterDedicated
                          ? *total - *startSegments.adapterDedicated : 0;
            // NVML gap is a heuristic, not a guaranteed spillover boundary.
            // If the ordinary budget already covers the explicitly requested
            // pressure or estimated gap, avoid an unnecessary growth cycle.
            const U64 target = total && startSegments.adapterDedicated
                             ? (std::min)(gap + 2*size, pressureMiB*MiB)
                             : pressureMiB*MiB;
            const U64 required = target + warmupReserve + 2*size + margin;
            if (initialCommitBudget < required ||
                !guard(preflight, warmupReserve + 2*size + margin, pct).empty()) {
                std::cerr << "UMA v2.7: independent pagefile growth before warm-up.\n";
                const auto growth = growCommitCapacity(log, primary.ctx, pressureMiB*MiB);
                if (!growth.grown) {
                    log.row(growth.spilloverEvidence ? "spillover_observed_bandwidth_not_measured" :
                            "spillover_bandwidth_not_measured", 0, 0, "", -1, -1,
                            "pagefile_growth_unconfirmed;ordinary_measurement_ceiling_unchanged");
                    return 2;
                }
                requireBudget(warmupReserve + 2*size + margin, pct);
            } else {
                log.row("pagefile_growth_skipped", 0, 0, "", -1, -1, "ordinary_commit_budget_sufficient_estimate");
            }
        }
        if (cpuThreads) {
            std::cerr << "UMA v2.7 CPU/GPU copy contention experiment (no spillover filler).\n";
            int major = 0;
            checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "COMPUTE_CAPABILITY_MAJOR");
            if (major < 9) throw std::runtime_error("CPU contention TMA requires compute capability >= 9");
            // Fixed host buffers must fit before allocation; they stay resident
            // in the sense of being touched, but Windows may still page them.
            requireBudget(cpuCopyFootprint(cpuThreads) + 2*size + 1664*MiB + margin, pct);
            CpuCopyLoad load(cpuThreads);
            requireBudget(2*64*MiB + 1280*MiB + margin, pct);
            {
                ProbeBuffer warm(64*MiB, primary.ctx);
                for (int m = 0; m < 3; ++m) measure(log, "cpu_contention_warmup", 0, warm, scratch, pct, m);
            }
            requireBudget(2*size + margin, pct);
            const auto before = log.row("cpu_contention_before_alloc", 0, size);
            ProbeBuffer buffer(size, primary.ctx);
            requireBudget(0, pct);
            const auto after = log.row("cpu_contention_after_alloc", 0, size);
            const auto placement = evidence(before, after, size);
            log.row("cpu_contention_allocation_evidence", 0, size, "", -1, -1,
                std::string(uma::name(placement)) + ";cpu_copy_threads=" + std::to_string(cpuThreads) +
                ";host_buffer_mib=" + std::to_string(cpuCopyFootprint(cpuThreads)/MiB));
            if (placement != uma::Evidence::DedicatedDominant && placement != uma::Evidence::SharedDominant) {
                log.row("cpu_contention_inconclusive", 0, size, "", -1, -1, "allocation_not_classified");
                return 2;
            }
            bool consistent = !externalGrowth(before, after);
            for (int m = 0; m < 3 && consistent; ++m) {
                for (int k = 0; k < 4; ++k) {
                    const bool loaded = k == 1 || k == 2;
                    const char* phase = k == 0 ? "cpu_idle_round_1" : k == 1 ? "cpu_copy_round_1" :
                                        k == 2 ? "cpu_copy_round_2" : "cpu_idle_round_2";
                    auto current = log.row("cpu_contention_pair_preflight", 0, size, "", -1, -1, phase);
                    if (!stablePair(after, current, size) || externalGrowth(after, current)) {
                        consistent = false; break;
                    }
                    const auto observed = measure(log, phase, 0, buffer, scratch, pct, m, loaded ? &load : nullptr);
                    if (!stablePair(after, observed.before, size) ||
                        !stablePair(after, observed.after, size) ||
                        externalGrowth(after, observed.before) ||
                        externalGrowth(after, observed.after)) {
                        consistent = false; break;
                    }
                }
            }
            log.row(consistent ? "cpu_contention_measurements_complete" : "cpu_contention_inconclusive",
                    0, size, "", -1, -1, "same_buffer_abba;aggregate_counter_check_not_residency_proof");
            if (!consistent) return 2;
            std::cerr << "CPU contention measurements complete; compare paired GPU bandwidth and CPU copy operation-window throughput. CSV: " << csvPath << '\n';
            return 0;
        }
        if (direct) {
            std::cerr << "UMA v2 direct allocation comparison (no pressure).\n";
            int canMap = 0, canRegister = 0, major = 0;
            checkCuda(cuDeviceGetAttribute(&canMap, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev), "CAN_MAP_HOST_MEMORY");
            checkCuda(cuDeviceGetAttribute(&canRegister, CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED, dev), "HOST_REGISTER_SUPPORTED");
            checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "COMPUTE_CAPABILITY_MAJOR");
            if (!canMap || !canRegister) throw std::runtime_error("Mapped/registered host memory not supported on this device");
            if (directTma && major < 9) throw std::runtime_error("TMA requires compute capability >= 9");
            const Allocation modes[] = {Allocation::Device, Allocation::SharedCached, Allocation::SharedUncached};
            const std::vector<int> metrics = directTma ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 2};
            // Prime all requested operations and paths before recording allocation deltas.
            // TMA first-use overhead in v1 was ~870 MiB; budget conservatively.
            requireBudget(2*64*MiB + (directTma ? 1280*MiB : 0) + margin, pct);
            for (auto mode : modes) {
                auto phase = std::string("warmup_") + allocationName(mode);
                requireBudget(2*64*MiB + margin, pct);
                ProbeBuffer warm(64*MiB, primary.ctx, mode);
                for (int m : metrics) measure(log, phase.c_str(), 0, warm, scratch, pct, m);
            }
            log.row("warmup_complete", 0, 0);
            // Hold the three equal-sized allocations together, with a full-size
            // staging allowance for the upstream device read plus safety margin.
            requireBudget(4*size + margin, pct);
            std::vector<std::unique_ptr<ProbeBuffer>> buffers;
            for (auto mode : modes) {
                std::string key = allocationName(mode);
                auto before = log.row(("before_alloc_"+key).c_str(), 0, size);
                requireBudget(size + size + margin, pct);
                buffers.push_back(std::make_unique<ProbeBuffer>(size, primary.ctx, mode));
                requireBudget(0, pct);
                auto after = log.row(("after_alloc_"+key).c_str(), 0, size);
                std::cerr << key << " allocation delta: dedicated="
                          << (double(after.dedicated)-double(before.dedicated))/MiB
                          << " MiB shared=" << (double(after.shared)-double(before.shared))/MiB << " MiB\n";
            }
            // Forward/reverse order for every metric: A B C C B A. All three
            // remain allocated, no added memory pressure, same measured kernel.
            for (int m : metrics) {
                for (int round = 0; round < 2; ++round) {
                    for (int k = 0; k < 3; ++k) {
                        int j = round == 0 ? k : 2-k;
                        auto phase = std::string(allocationName(modes[j])) + "_round_" + std::to_string(round+1);
                        measure(log, phase.c_str(), 0, *buffers[j], scratch, pct, m);
                    }
                }
            }
            for (int j = 2; j >= 0; --j) {
                std::string key = allocationName(modes[j]);
                log.row(("before_release_"+key).c_str(), 0, size);
                buffers[j].reset();
                log.row(("after_release_"+key).c_str(), 0, size);
            }
            log.row("complete", 0, 0);
            std::cerr << "UMA direct experiment completed. Allocation names indicate API, not proven residency/cache hit rate. CSV: " << csvPath << '\n';
            return 0;
        }
        // Warm all device operations before any placement snapshot.
        std::cerr << "UMA v2.11 GPU-exclusive spillover experiment.\n";
        int major = 0;
        checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "COMPUTE_CAPABILITY_MAJOR");
        if (major < 9) throw std::runtime_error("Spillover TMA requires compute capability >= 9");
        requireBudget(2*64*MiB + 1280*MiB + margin, pct);
        {
            ProbeBuffer warm(64*MiB, primary.ctx);
            for (int m = 0; m < 3; ++m) measure(log, "warmup_device", 0, warm, scratch, pct, m);
        }
        log.row("warmup_complete", 0, 0);
        requireBudget(2*size + margin, pct);
        auto beforeA = log.row("before_a", 0, size);
        auto a = std::make_unique<ProbeBuffer>(size, primary.ctx);
        requireBudget(0, pct);
        auto afterA = log.row("after_a", 0, size);
        auto aEvidence = evidence(beforeA, afterA, size);
        log.row("a_allocation_evidence", 0, size, "", -1, -1, uma::name(aEvidence));
        if (aEvidence != uma::Evidence::DedicatedDominant) {
            a.reset();
            log.row("spillover_not_observed", 0, 0, "", -1, -1, "initial_a_not_dedicated_dominant");
            return 2;
        }
        for (int m = 0; m < 3; ++m) measure(log, "a_baseline", 0, *a, scratch, pct, m);
        auto anchor = log.row("before_pressure", 0, size);
        std::vector<std::unique_ptr<ProbeBuffer>> filler;
        U64 held = 0;
        const U64 requested = pressureMiB * MiB;
        // On this WDDM device NVML reports the framebuffer-memory total.
        // This is a planning hint only, not a driver placement boundary.
        const auto reportedTotal = log.reportedMemoryTotal();
        auto snapshot = anchor;
        const auto initial = systemMemory();
        const U64 measurementReserve = 2*size + margin;
        // Leave room for ordinary commit fluctuations, not only the next
        // allocation. This is a best-effort filler planning margin, not
        // a new hard requirement for the actual measurement.
        constexpr U64 pairSlack = 512*MiB;
        const U64 fillerReserve = measurementReserve + pairSlack;
        const unsigned pressurePct = pct;
        const U64 ceiling = U64(static_cast<long double>(initial.limit) * pressurePct / 100);
        auto subtract = [](U64 x, U64 y) -> U64 { return x > y ? x-y : 0; };
        const U64 commitBudget = subtract(
            (std::min)(subtract(ceiling, initial.commit),
                       subtract(subtract(initial.limit, initial.commit), reserve)),
            measurementReserve);
        const U64 physicalBudget = subtract(subtract(initial.available, reserve), measurementReserve);
        const U64 cudaBudget = subtract(subtract(initial.cudaFree, cudaReserve), measurementReserve);
        std::ostringstream plan;
        plan << "cap_mib=" << requested/MiB
             << ";normal_commit_pct=" << normalCeilingPct << ";measurement_commit_pct=" << pct
             << ";pressure_commit_pct=" << pressurePct
             << ";high_commit_diagnostic=" << (pct > normalCeilingPct ? 1 : 0)
             << ";pagefile_growth_opt_in=" << (growPagefile ? 1 : 0)
             << ";growth_target_bps=" << growthTargetBps
             << ";growth_resume_bps=" << growthResumeBps
             << ";commit_budget_mib=" << commitBudget/MiB
             << ";measurement_reserve_mib=" << measurementReserve/MiB
             << ";filler_planning_reserve_mib=" << fillerReserve/MiB
             << ";physical_snapshot_budget_mib=" << physicalBudget/MiB
             << ";cuda_budget_mib=" << cudaBudget/MiB;
        if (reportedTotal) plan << ";nvml_reported_total_mib=" << *reportedTotal/MiB;
        if (reportedTotal && anchor.adapterDedicated) {
            const U64 gap = subtract(*reportedTotal, *anchor.adapterDedicated);
            plan << ";estimated_dedicated_gap_mib=" << gap/MiB;
            if ((std::min)({requested, commitBudget, cudaBudget}) < gap)
                plan << ";boundary_may_be_outside_initial_budget";
        }
        log.row("pressure_plan", 0, size, "", -1, -1, plan.str());
        // A shared cushion avoids hovering at the dedicated boundary.
        // This is aggregate process Shared above the pre-filler anchor,
        // measured with B absent. It is not individual filler residency.
        constexpr U64 sharedTarget = 2*GiB;
        constexpr U64 sharedLowWater = GiB;
        constexpr U64 refillStep = 512*MiB;
        constexpr unsigned maxAttempts = 3; // initial + two retries per metric
        auto sharedExtra = [&](const Segments& state) {
            return subtract(state.shared, anchor.shared);
        };
        auto fillTo = [&](U64 target) {
            std::string stop = "requested_cap";
            for (;;) {
                const auto current = log.row("pressure_check", held, 0);
                if (externalGrowth(snapshot, current))
                    throw std::runtime_error("External GPU accounting jump before pressure allocation");
                snapshot = current;
                const U64 extra = sharedExtra(current);
                if (extra >= target) { stop = "shared_cushion_target_reached"; break; }
                if (held >= requested) break;
                U64 step = 256*MiB;
                if (extra >= 128*MiB) {
                    // Once spillover is observed, fill in meaningful chunks.
                    step = refillStep;
                } else if (reportedTotal && current.adapterDedicated) {
                    const U64 gap = subtract(*reportedTotal, *current.adapterDedicated);
                    step = gap > 8*GiB ? GiB : gap > 2*GiB ? 256*MiB : 64*MiB;
                }
                const auto memory = systemMemory();
                // Smaller steps before crossing the boundary. After crossing,
                // the actual projected budget decides, not an 88% step clamp.
                if (extra < 128*MiB && pct > normalCeilingPct) {
                    if (atLeastCommitBps(memory.commit, memory.limit, 8800))
                        step = (std::min)(step, 64*MiB);
                    else if (atLeastCommitBps(memory.commit, memory.limit, 8000))
                        step = (std::min)(step, 256*MiB);
                }
                U64 chunk = (std::min)(step, requested-held);
                if (extra >= 128*MiB)
                    chunk = (std::min)(chunk, (std::max)(64*MiB, target-extra));
                auto reason = guard(memory, chunk + fillerReserve, pressurePct);
                while (!reason.empty() && chunk > 64*MiB) {
                    chunk = (std::min)(chunk > 256*MiB ? 256*MiB : 64*MiB, requested-held);
                    reason = guard(memory, chunk + fillerReserve, pressurePct);
                }
                if (!reason.empty()) {
                    stop = reason + ";" + budgetDetails(memory, chunk + fillerReserve, pressurePct);
                    break;
                }
                const auto fresh = systemMemory();
                reason = guard(fresh, chunk + fillerReserve, pressurePct);
                if (!reason.empty()) {
                    stop = reason + ";" + budgetDetails(fresh, chunk + fillerReserve, pressurePct);
                    break;
                }
                // Allocation or CUDA failures are not ordinary placement drift.
                // Let RAII unwind on failures instead of retrying allocations.
                filler.push_back(std::make_unique<ProbeBuffer>(chunk, primary.ctx));
                held += chunk;
                requireBudget(0, pressurePct);
                const auto now = log.row("pressure", held, chunk);
                requireBudget(0, pressurePct);
                if (externalGrowth(current, now))
                    throw std::runtime_error("External GPU accounting jump after pressure allocation");
                snapshot = now;
            }
            log.row("shared_cushion_status", held, 0, "", -1, -1,
                    "target_mib=" + std::to_string(target/MiB) +
                    ";observed_extra_shared_mib=" + std::to_string(sharedExtra(snapshot)/MiB) +
                    ";stop=" + stop);
        };
        // If background commit consumed the reservation, give measurement
        // priority over the cushion. Release only our newest filler chunks,
        // with B absent. Never close or modify other processes. Prefer an
        // extra 512 MiB headroom, but accept the actual hard budget when
        // more trimming would sacrifice all observed spillover.
        auto makePairRoom = [&](U64 required) {
            constexpr unsigned maxTrimChunks = 32;
            constexpr U64 maxTrimBytes = 2*GiB;
            U64 trimmed = 0;
            for (unsigned i = 0; i < maxTrimChunks; ++i) {
                const auto mem = systemMemory();
                const auto hard = guard(mem, required, pct);
                const auto preferred = guard(mem, required + pairSlack, pct);
                if (preferred.empty() || filler.empty()) break;
                const auto bytes = U64(filler.back()->getBufferSize());
                if (bytes > maxTrimBytes-trimmed) break;
                const auto before = log.row("pressure_trim_before", held, bytes, "", -1, -1,
                    "reason=" + preferred + ";hard_budget=" + (hard.empty() ? "pass" : hard));
                if (externalGrowth(snapshot, before))
                    throw std::runtime_error("External GPU accounting jump before filler trim");
                if (hard.empty() && sharedExtra(before) <= bytes + 128*MiB) {
                    snapshot = before;
                    break;
                }
                filler.pop_back();
                held -= bytes;
                trimmed += bytes;
                // WDDM/system counters can lag cuMemFree. Poll briefly,
                // but do not allocate or wait indefinitely.
                for (int j = 0; j < 3; ++j) {
                    if (guard(systemMemory(), required + pairSlack, pct).empty()) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                const auto after = log.row("pressure_trim_after", held, bytes, "", -1, -1,
                    "trimmed_total_mib=" + std::to_string(trimmed/MiB));
                if (externalGrowth(before, after))
                    throw std::runtime_error("External GPU accounting jump during filler trim");
                snapshot = after;
            }
            const auto mem = systemMemory();
            const auto reason = guard(mem, required, pct);
            log.row("pair_budget_status", held, 0, "", -1, -1,
                std::string(reason.empty() ? "ready" : "blocked_" + reason) +
                ";trimmed_mib=" + std::to_string(trimmed/MiB) +
                ";" + budgetDetails(mem, required, pct));
            return reason.empty();
        };
        fillTo(sharedTarget);
        const char* metricNames[] = {"sm_read", "tma_read", "sm_write"};
        bool allMetrics = true;
        for (int m = 0; m < 3; ++m) {
            bool accepted = false;
            bool forceRefill = false;
            for (unsigned attempt = 1; attempt <= maxAttempts && !accepted; ++attempt) {
                const auto current = log.row("pair_attempt_preflight", held, size, metricNames[m], -1, -1,
                                             "attempt=" + std::to_string(attempt));
                if (externalGrowth(snapshot, current))
                    throw std::runtime_error("External GPU accounting jump between paired attempts");
                snapshot = current;
                const U64 extra = sharedExtra(current);
                if (extra < sharedLowWater || forceRefill) {
                    // Refill only with B released. If B was not shared,
                    // attempt another 512 MiB beyond the current cushion.
                    const U64 goal = forceRefill ?
                        (std::max)(sharedTarget, extra + refillStep) : sharedTarget;
                    fillTo(goal);
                }
                forceRefill = false;
                if (!makePairRoom(measurementReserve)) {
                    const auto budget = systemMemory();
                    const auto reason = guard(budget, measurementReserve, pct);
                    log.row("pair_metric_status", held, size, metricNames[m], -1, -1,
                            "blocked_by_guard;" + reason + ";" + budgetDetails(budget, measurementReserve, pct));
                    break;
                }
                const std::string attemptNote = "attempt=" + std::to_string(attempt);
                const auto beforeB = log.row("before_b", held, size, metricNames[m], -1, -1, attemptNote);
                if (externalGrowth(snapshot, beforeB))
                    throw std::runtime_error("External GPU accounting jump before B allocation");
                // If commit moved again after the budget snapshot, retry
                // with B absent rather than losing the whole experiment.
                const auto finalBudget = systemMemory();
                if (!guard(finalBudget, measurementReserve, pct).empty()) {
                    log.row("pair_attempt_status", held, size, metricNames[m], -1, -1,
                            attemptNote + ";budget_changed_before_b");
                    continue;
                }
                auto b = std::make_unique<ProbeBuffer>(size, primary.ctx);
                requireBudget(0, pct);
                const auto afterB = log.row("after_b", held, size, metricNames[m], -1, -1, attemptNote);
                const auto bEvidence = evidence(beforeB, afterB, size);
                if (externalGrowth(beforeB, afterB))
                    throw std::runtime_error("External GPU accounting jump during B allocation");
                const auto pairedAnchor = log.row("b_allocation_evidence", held, size, metricNames[m], -1, -1,
                    attemptNote + ";" + uma::name(bEvidence));
                if (externalGrowth(afterB, pairedAnchor))
                    throw std::runtime_error("External GPU accounting jump after B allocation");
                bool consistent = bEvidence == uma::Evidence::SharedDominant &&
                                  stablePair(afterB, pairedAnchor, size);
                unsigned measured = 0;
                auto checkPair = [&](const Segments& state) {
                    if (externalGrowth(pairedAnchor, state))
                        throw std::runtime_error("External GPU accounting jump during paired measurement");
                    return stablePair(pairedAnchor, state, size);
                };
                if (bEvidence == uma::Evidence::SharedDominant) {
                    for (int k = 0; k < 4; ++k) {
                        const bool isA = k == 0 || k == 3;
                        const char* phase = isA ? (k == 0 ? "a_paired_round_1" : "a_paired_round_2")
                                                : (k == 1 ? "b_paired_round_1" : "b_paired_round_2");
                        const auto pre = log.row("pair_preflight", held, size, metricNames[m], -1, -1,
                                                 attemptNote + ";phase=" + phase);
                        if (!checkPair(pre)) consistent = false;
                        // Earlier attempts restart on drift. Last attempt
                        // collects the rest as explicitly provisional data.
                        if (!consistent && attempt < maxAttempts) break;
                        // Full staging allowance still required. If it
                        // disappeared while B is held, release B below and
                        // let the next attempt trim. No allocation here.
                        const auto stageBudget = systemMemory();
                        const auto stageReason = guard(stageBudget, size + margin, pct);
                        if (!stageReason.empty()) {
                            consistent = false;
                            log.row("pair_sample_status", held, size, metricNames[m], -1, -1,
                                attemptNote + ";phase=" + phase + ";staging_budget_changed;" +
                                stageReason + ";" + budgetDetails(stageBudget, size + margin, pct));
                            break;
                        }
                        const auto observed = measure(log, phase, held, isA ? *a : *b, scratch, pct, m);
                        ++measured;
                        const bool beforeStable = checkPair(observed.before);
                        const bool afterStable = checkPair(observed.after);
                        if (!beforeStable || !afterStable) consistent = false;
                        log.row("pair_sample_status", held, size, metricNames[m], -1, -1,
                            attemptNote + ";phase=" + phase +
                            (consistent ? ";anchor_consistent" : ";provisional_accounting_drift"));
                        if (!consistent && attempt < maxAttempts) break;
                    }
                }
                const auto beforeReleaseB = log.row("before_b_release", held, size, metricNames[m], -1, -1, attemptNote);
                const bool releaseAnchorStable = checkPair(beforeReleaseB);
                b.reset();
                const auto afterReleaseB = log.row("after_b_release", held, size, metricNames[m], -1, -1, attemptNote);
                if (externalGrowth(beforeReleaseB, afterReleaseB))
                    throw std::runtime_error("External GPU accounting jump during B release");
                const auto bRelease = evidence(afterReleaseB, beforeReleaseB, size);
                log.row("b_release_evidence", held, size, metricNames[m], -1, -1,
                        attemptNote + ";" + uma::name(bRelease));
                snapshot = afterReleaseB;
                accepted = consistent && releaseAnchorStable && measured == 4 &&
                           bRelease == uma::Evidence::SharedDominant;
                log.row("pair_attempt_status", held, size, metricNames[m], -1, -1,
                    attemptNote + ";samples=" + std::to_string(measured) +
                    (accepted ? ";accepted_pending_a_release" : ";provisional_or_unclassified"));
                // Don't grow pressure merely because of a small aggregate
                // drift if the cushion is still adequate. Revalidate fresh B.
                forceRefill = bEvidence != uma::Evidence::SharedDominant ||
                              bRelease != uma::Evidence::SharedDominant;
            }
            allMetrics = allMetrics && accepted;
            log.row("pair_metric_status", held, size, metricNames[m], -1, -1,
                    accepted ? "accepted_pending_a_release" : "inconclusive");
        }
        filler.clear();
        log.row("after_pressure_release", 0, size);
        for (int m = 0; m < 3; ++m) measure(log, "a_recovery", 0, *a, scratch, pct, m);
        auto beforeReleaseA = log.row("before_a_release", 0, size);
        a.reset();
        auto afterReleaseA = log.row("after_a_release", 0, size);
        auto aRelease = evidence(afterReleaseA, beforeReleaseA, size);
        log.row("a_release_evidence", 0, size, "", -1, -1, uma::name(aRelease));
        if (!allMetrics || aRelease != uma::Evidence::DedicatedDominant) {
            log.row("spillover_inconclusive", 0, 0, "", -1, -1, "pair_drift_or_release_mismatch");
            return 2;
        }
        log.row("complete", 0, 0, "", -1, -1,
            std::string("allocation_and_release_deltas_consistent_not_pointer_residency;measurement_commit_ceiling_pct=")
            + std::to_string(pct) + ";high_commit_diagnostic=" + (pct > normalCeilingPct ? "1" : "0"));
        std::cerr << "UMA spillover experiment completed; aggregate evidence consistent with A dedicated / B shared, not proof of individual pointer residency. CSV: " << csvPath << '\n';
        return 0;
    } catch (const std::exception& e) {
        // Buffers are destroyed on stack unwind; process exit reclaims any remaining allocations.
        // Context is gone: leave unavailable counters blank. Fatal upstream
        // assertions can still bypass this catch.
        csv << ',' << GetCurrentProcessId() << ",error";
        for (int column = 4; column <= 14; ++column) csv << ',';
        csv << ',' << csvField(e.what()) << ",,,,,," << unixMs() << '\n';
        csv.flush();
        std::cerr << "UMA experiment stopped: " << e.what() << " (partial CSV: " << csvPath << ")\n";
        return 1;
    }
}
