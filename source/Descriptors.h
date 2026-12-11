#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace binmatch
{

// `count` random descriptors of kWordsPerDescriptor words each, reproducible for a given seed.
std::vector<uint64_t> GenerateRandomDescriptors(size_t count, uint64_t seed);

} // namespace binmatch
