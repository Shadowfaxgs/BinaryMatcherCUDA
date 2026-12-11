#include "Descriptors.h"

#include <random>

#include "BinaryMatcher.h"

namespace binmatch
{

std::vector<uint64_t> GenerateRandomDescriptors(size_t count, uint64_t seed)
{
    std::mt19937_64 generator(seed);
    std::vector<uint64_t> descriptors(count * kWordsPerDescriptor);
    for(uint64_t& word : descriptors)
    {
        word = generator();
    }
    return descriptors;
}

} // namespace binmatch
