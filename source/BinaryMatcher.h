#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace binmatch
{

// Descriptors are 512-bit binary descriptors (e.g. ORB with 64 bytes), stored as 8 uint64_t words each.
constexpr size_t kWordsPerDescriptor = 8;
constexpr size_t kDescriptorBytes = kWordsPerDescriptor * sizeof(uint64_t);

// Threads per block. The shared-memory kernels load train descriptors in tiles of this size, so the query
// and train descriptor counts must both be multiples of it.
constexpr size_t kBlockSize = 32;

enum class MatcherKernel
{
    Naive,
    SharedMem,
    SharedMem64Bit,
    SharedMem64BitOptimized,
    TensorCore, // 1-bit tensor core matrix multiply (AND + popcount); needs compute capability 8.0+
};

constexpr std::array<MatcherKernel, 5> kAllMatcherKernels = {
    MatcherKernel::Naive,
    MatcherKernel::SharedMem,
    MatcherKernel::SharedMem64Bit,
    MatcherKernel::SharedMem64BitOptimized,
    MatcherKernel::TensorCore,
};

const char* ToString(MatcherKernel kernel);

// True if the current CUDA device can run `kernel`.
bool IsKernelSupported(MatcherKernel kernel);

// True if `count` descriptors can be passed to LaunchMatcher.
bool IsValidDescriptorCount(size_t count);

// Finds, for every query descriptor, the train descriptor with the smallest Hamming distance. Ties go to the
// lowest train index. All pointers are device pointers; `matches` and `distances` hold `queryCount` entries.
// The launch is asynchronous on the default stream.
// Throws std::invalid_argument if a count is not valid, std::runtime_error if the kernel is not supported on
// the current device or the launch fails.
void LaunchMatcher(MatcherKernel kernel,
                   const uint64_t* queryDescriptors, size_t queryCount,
                   const uint64_t* trainDescriptors, size_t trainCount,
                   uint32_t* matches, uint16_t* distances);

} // namespace binmatch
