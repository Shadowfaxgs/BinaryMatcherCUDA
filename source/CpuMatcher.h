#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace binmatch
{

struct Match
{
    uint32_t trainIndex = 0;
    uint16_t distance = 0;
};

// Hamming distance between two descriptors of kWordsPerDescriptor words each.
uint16_t HammingDistance(const uint64_t* a, const uint64_t* b);

// Brute-force reference matcher: for every query, the train descriptor with the smallest Hamming distance,
// ties going to the lowest train index (the same rule as the CUDA kernels).
std::vector<Match> MatchOnCpu(const std::vector<uint64_t>& queryDescriptors,
                              const std::vector<uint64_t>& trainDescriptors);

} // namespace binmatch
