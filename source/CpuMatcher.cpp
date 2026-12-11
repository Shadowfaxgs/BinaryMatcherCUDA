#include "CpuMatcher.h"

#include <bitset>
#include <stdexcept>

#include "BinaryMatcher.h"

namespace binmatch
{

uint16_t HammingDistance(const uint64_t* a, const uint64_t* b)
{
    size_t distance = 0;
    for(size_t word = 0; word < kWordsPerDescriptor; ++word)
    {
        distance += std::bitset<64>(a[word] ^ b[word]).count();
    }
    return static_cast<uint16_t>(distance);
}

std::vector<Match> MatchOnCpu(const std::vector<uint64_t>& queryDescriptors,
                              const std::vector<uint64_t>& trainDescriptors)
{
    if(queryDescriptors.size() % kWordsPerDescriptor != 0 || trainDescriptors.size() % kWordsPerDescriptor != 0)
    {
        throw std::invalid_argument("Descriptor buffers must hold whole descriptors");
    }

    const size_t queryCount = queryDescriptors.size() / kWordsPerDescriptor;
    const size_t trainCount = trainDescriptors.size() / kWordsPerDescriptor;

    std::vector<Match> matches(queryCount);
    for(size_t query = 0; query < queryCount; ++query)
    {
        const uint64_t* queryDescriptor = &queryDescriptors[query * kWordsPerDescriptor];
        Match best{0, static_cast<uint16_t>(kWordsPerDescriptor * 64 + 1)};

        for(size_t train = 0; train < trainCount; ++train)
        {
            const uint16_t distance = HammingDistance(queryDescriptor, &trainDescriptors[train * kWordsPerDescriptor]);
            if(distance < best.distance)
            {
                best = {static_cast<uint32_t>(train), distance};
            }
        }

        matches[query] = best;
    }
    return matches;
}

} // namespace binmatch
