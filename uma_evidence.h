// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Conservative classifier of counter DELTAS, not CUDA pointer residency.
namespace uma {
enum class Evidence { DedicatedDominant, SharedDominant, Mixed, Unknown };
constexpr double absValue(double x) { return x < 0 ? -x : x; }
constexpr Evidence classify(std::uint64_t d0, std::uint64_t s0,
                            std::uint64_t d1, std::uint64_t s1,
                            std::uint64_t bytes) {
    if (!bytes) return Evidence::Unknown;
    const double d = double(d1) - double(d0);
    const double sh = double(s1) - double(s0);
    const double size = double(bytes), tolerance = size * 0.10;
    if (absValue(d - size) <= tolerance && absValue(sh) <= tolerance)
        return Evidence::DedicatedDominant;
    if (absValue(sh - size) <= tolerance && absValue(d) <= tolerance)
        return Evidence::SharedDominant;
    if (d > tolerance && sh > tolerance && absValue(d + sh - size) <= tolerance)
        return Evidence::Mixed;
    return Evidence::Unknown;
}
constexpr const char* name(Evidence e) {
    switch (e) {
    case Evidence::DedicatedDominant: return "dedicated_dominant";
    case Evidence::SharedDominant: return "shared_dominant";
    case Evidence::Mixed: return "mixed";
    default: return "unknown";
    }
}
constexpr bool stable(std::uint64_t d0, std::uint64_t s0,
                      std::uint64_t d1, std::uint64_t s1,
                      std::uint64_t bytes) {
    const double tolerance = double(bytes) * 0.10;
    return bytes && absValue(double(d1)-double(d0)) <= tolerance &&
                    absValue(double(s1)-double(s0)) <= tolerance;
}
static_assert(classify(1000, 100, 1100, 100, 100) == Evidence::DedicatedDominant);
static_assert(classify(1000, 100, 1001, 200, 100) == Evidence::SharedDominant);
static_assert(classify(1000, 100, 1040, 160, 100) == Evidence::Mixed);
static_assert(classify(1000, 100, 950, 250, 100) == Evidence::Unknown);
static_assert(classify(1000, 100, 1000, 100, 100) == Evidence::Unknown);
static_assert(classify(1000, 100, 1100, 100, 0) == Evidence::Unknown);
static_assert(stable(1000, 100, 1005, 103, 100));
static_assert(!stable(1000, 100, 980, 120, 100));
} // namespace uma
