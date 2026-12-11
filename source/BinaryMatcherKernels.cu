#include "BinaryMatcher.h"

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "CudaUtils.h"

namespace binmatch
{
namespace
{

constexpr size_t BLOCK_SIZE = kBlockSize;
constexpr size_t WORDS_IN_DESCRIPTOR = kWordsPerDescriptor;
constexpr size_t SH_MEM_NUM_BLKS_32_BITS = 2 * kWordsPerDescriptor;
constexpr size_t SH_MEM_NUM_BLKS_64_BITS = kWordsPerDescriptor;

__global__ void BinaryMatcherNaive(
    const uint64_t* __restrict__ queryDescriptors, const uint64_t* __restrict__ trainDescriptors,
    const size_t numberOfQueryDescriptors, const size_t numberOfTrainDescriptors,
    uint32_t* __restrict__ matches, uint16_t* __restrict__ distances)
{
    int threadId = blockDim.x * blockIdx.x + threadIdx.x;

    if(threadId < numberOfQueryDescriptors)
    {
        uint16_t distance;
        uint16_t minDistance = 513;
        uint32_t matchId = 0;

        for(size_t i = 0; i < numberOfTrainDescriptors; i++)
        {
            distance = 0;

#pragma unroll WORDS_IN_DESCRIPTOR
            for (size_t j = 0; j < WORDS_IN_DESCRIPTOR; j++)
            {
                distance += __popcll(
                    queryDescriptors[threadId * WORDS_IN_DESCRIPTOR + j] ^
                    trainDescriptors[i * WORDS_IN_DESCRIPTOR + j]);
            }
        
            if(distance < minDistance)
            {
                minDistance = distance;
                matchId = i;
            }
        }

        matches[threadId] = matchId;
        distances[threadId] = minDistance;
    }
}

__global__ void BinaryMatcherWithSharedMem(
    const  uint32_t * __restrict__ queryDescriptors, const uint32_t * __restrict__ trainDescriptors,
    const size_t numberOfQueryDescriptors, const size_t numberOfTrainDescriptors,
    uint32_t * __restrict__ matches,  uint16_t* __restrict__ distances)
{
    __shared__ uint32_t trainDescriptorsShared[SH_MEM_NUM_BLKS_32_BITS * BLOCK_SIZE];
    
    int threadId = blockDim.x * blockIdx.x + threadIdx.x;

    if(threadId < numberOfQueryDescriptors)
    {
        uint16_t distance;
        uint16_t minDistance = 513;
        uint32_t matchId = 0;

        for(size_t i = 0; i < numberOfTrainDescriptors; i += BLOCK_SIZE)
        {
#pragma unroll SH_MEM_NUM_BLKS_32_BITS
            for(size_t j = 0; j < SH_MEM_NUM_BLKS_32_BITS; j++)
            {
                trainDescriptorsShared[threadIdx.x * SH_MEM_NUM_BLKS_32_BITS + j] = trainDescriptors[
                    (i + threadIdx.x) * SH_MEM_NUM_BLKS_32_BITS + j];
            }

            __syncthreads();

            for(size_t j = 0; j < BLOCK_SIZE; j++)
            {
                distance = 0;

#pragma unroll SH_MEM_NUM_BLKS_32_BITS
                for(size_t k = 0; k < SH_MEM_NUM_BLKS_32_BITS; k++)
                {
                    distance += __popc(
                        queryDescriptors[threadId * SH_MEM_NUM_BLKS_32_BITS + k] ^
                        trainDescriptorsShared[j * SH_MEM_NUM_BLKS_32_BITS + k]);
                }

                if(distance < minDistance)
                {
                    matchId = i + j;
                    minDistance = distance;
                }
            }
        }

        matches[threadId] = matchId;
        distances[threadId] = minDistance;
    }
}

__global__ void BinaryMatcherWithSharedMem64Bit(
    const uint64_t* __restrict__ queryDescriptors, const uint64_t* __restrict__ trainDescriptors,
    const size_t numberOfQueryDescriptors, const size_t numberOfTrainDescriptors,
    uint32_t* __restrict__ matches, uint16_t* __restrict__ distances)
{
    __shared__ uint64_t trainDescriptorsShared [SH_MEM_NUM_BLKS_64_BITS * BLOCK_SIZE];
    
    int threadId = blockDim.x * blockIdx.x + threadIdx.x;

    if(threadId < numberOfQueryDescriptors)
    {
        uint16_t distance;
        uint16_t minDistance = 513;
        uint32_t matchId = 0;

        for(size_t i = 0; i < numberOfTrainDescriptors; i += BLOCK_SIZE)
        {
#pragma unroll SH_MEM_NUM_BLKS_64_BITS
            for(size_t j = 0; j < SH_MEM_NUM_BLKS_64_BITS; j++)
            {
                trainDescriptorsShared[threadIdx.x * SH_MEM_NUM_BLKS_64_BITS + j] = trainDescriptors[
                    (i + threadIdx.x) * SH_MEM_NUM_BLKS_64_BITS + j];
            }

            __syncthreads();

            for(size_t j = 0; j < BLOCK_SIZE; j++)
            {
                distance = 0;

#pragma unroll SH_MEM_NUM_BLKS_64_BITS
                for (size_t k = 0; k < SH_MEM_NUM_BLKS_64_BITS; k++)
                {
                    distance += __popcll(
                        queryDescriptors[threadId * SH_MEM_NUM_BLKS_64_BITS + k] ^
                        trainDescriptorsShared[j * SH_MEM_NUM_BLKS_64_BITS + k]);
                }

                if(distance < minDistance)
                {
                    matchId = i + j;
                    minDistance = distance;
                }
            }
        }

        matches[threadId] = matchId;
        distances[threadId] = minDistance;
    }
}

__global__ void BinaryMatcherWithSharedMem64BitOptimized(
    const uint64_t* __restrict__ queryDescriptors, const uint64_t* __restrict__ trainDescriptors,
    const size_t numberOfQueryDescriptors, const size_t numberOfTrainDescriptors,
    uint32_t* __restrict__ matches, uint16_t* __restrict__ distances)
{   
    __shared__ uint64_t trainDescriptorsShared[SH_MEM_NUM_BLKS_64_BITS * BLOCK_SIZE];
    
    int threadId = blockDim.x * blockIdx.x + threadIdx.x;

    if(threadId < numberOfQueryDescriptors)
    {
        uint16_t distance;
        uint16_t minDistance = 513;
        uint32_t matchId = 0;

        for(size_t i = 0; i < numberOfTrainDescriptors; i += BLOCK_SIZE)
        {
            __syncthreads();

#pragma unroll SH_MEM_NUM_BLKS_64_BITS
            for (size_t j = 0; j < SH_MEM_NUM_BLKS_64_BITS; j++)
            {
                trainDescriptorsShared[threadIdx.x + BLOCK_SIZE * j] = trainDescriptors[
                    i * SH_MEM_NUM_BLKS_64_BITS + threadIdx.x + BLOCK_SIZE * j];
            }

            __syncthreads();

            for(size_t j = 0; j < BLOCK_SIZE; j++)
            {
                distance = 0;

#pragma unroll SH_MEM_NUM_BLKS_64_BITS
                for (size_t k = 0; k < SH_MEM_NUM_BLKS_64_BITS; k++)
                {
                    distance += __popcll(
                        queryDescriptors[threadId * SH_MEM_NUM_BLKS_64_BITS + k] ^
                        trainDescriptorsShared[j * SH_MEM_NUM_BLKS_64_BITS + k]);
                }

                if(distance < minDistance)
                {
                    matchId = i + j;
                    minDistance = distance;
                }
            }
        }

        matches[threadId] = matchId;
        distances[threadId] = minDistance;
    }
}

} // namespace

const char* ToString(MatcherKernel kernel)
{
    switch(kernel)
    {
        case MatcherKernel::Naive: return "Naive";
        case MatcherKernel::SharedMem: return "SharedMem";
        case MatcherKernel::SharedMem64Bit: return "SharedMem64Bit";
        case MatcherKernel::SharedMem64BitOptimized: return "SharedMem64BitOptimized";
    }
    return "Unknown";
}

bool IsValidDescriptorCount(size_t count)
{
    return count > 0 && count % kBlockSize == 0;
}

void LaunchMatcher(MatcherKernel kernel,
                   const uint64_t* queryDescriptors, size_t queryCount,
                   const uint64_t* trainDescriptors, size_t trainCount,
                   uint32_t* matches, uint16_t* distances)
{
    if(!IsValidDescriptorCount(queryCount) || !IsValidDescriptorCount(trainCount))
    {
        throw std::invalid_argument("Descriptor counts must be positive multiples of " +
                                    std::to_string(kBlockSize) + ", got query " + std::to_string(queryCount) +
                                    " and train " + std::to_string(trainCount));
    }

    const dim3 grid(static_cast<unsigned int>(queryCount / kBlockSize));
    const dim3 block(static_cast<unsigned int>(kBlockSize));

    switch(kernel)
    {
        case MatcherKernel::Naive:
            BinaryMatcherNaive<<<grid, block>>>(
                queryDescriptors, trainDescriptors, queryCount, trainCount, matches, distances);
            break;
        case MatcherKernel::SharedMem:
            BinaryMatcherWithSharedMem<<<grid, block>>>(
                reinterpret_cast<const uint32_t*>(queryDescriptors),
                reinterpret_cast<const uint32_t*>(trainDescriptors),
                queryCount, trainCount, matches, distances);
            break;
        case MatcherKernel::SharedMem64Bit:
            BinaryMatcherWithSharedMem64Bit<<<grid, block>>>(
                queryDescriptors, trainDescriptors, queryCount, trainCount, matches, distances);
            break;
        case MatcherKernel::SharedMem64BitOptimized:
            BinaryMatcherWithSharedMem64BitOptimized<<<grid, block>>>(
                queryDescriptors, trainDescriptors, queryCount, trainCount, matches, distances);
            break;
        default:
            throw std::invalid_argument("Unknown matcher kernel");
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace binmatch
