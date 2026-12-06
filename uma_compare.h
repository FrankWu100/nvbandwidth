// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <string>

// Windows-only opt-in experiment, deliberately separate from the default suite.
int runUmaCompare(const std::string& csvPath, std::uint64_t bufferMiB,
                  std::uint64_t pressureMiB, std::uint32_t commitLimitPct,
                  bool direct, bool directTma, bool growPagefile, std::uint32_t cpuThreads, bool liveProbe,
                  void (*prepareKernels)());
