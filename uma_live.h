// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
// Uses the caller's current CUDA context and already allocated buffers.
// Throws on CUDA error or checksum mismatch. No full-sized host staging.
double umaLiveBandwidth(void* data, void* scratch, std::size_t bytes,
                        bool write, unsigned iterations);
