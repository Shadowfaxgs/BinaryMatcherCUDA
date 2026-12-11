#include "BinaryMatcher.h"

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cuda_pipeline.h>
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

// ---------------------------------------------------------------------------------------------------------------
// Tensor core kernel (compute capability 8.0+)
//
// Uses the identity  hamming(q, t) = popc(q) + popc(t) - 2 * popc(q & t)  and computes popc(q & t) for a tile
// of 16 queries x 8 train descriptors at once with the 1-bit tensor core instruction
//   mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
// A 512-bit descriptor is two k-steps of 256 bits.
//
// Fragment layouts (PTX ISA, m16n8k256 .b1), with lane = 4 * groupId + threadInGroup:
//   A (16 x 256, row-major): a0 = row groupId,   bits [32 * threadInGroup, +32)
//                            a1 = row groupId+8, bits [32 * threadInGroup, +32)
//                            a2 = row groupId,   bits [32 * threadInGroup + 128, +32)
//                            a3 = row groupId+8, bits [32 * threadInGroup + 128, +32)
//   B (256 x 8, col-major):  b0 = col groupId,   bits [32 * threadInGroup, +32)
//                            b1 = col groupId,   bits [32 * threadInGroup + 128, +32)
//   C (16 x 8):              c0, c1 = row groupId,   cols 2 * threadInGroup, +1
//                            c2, c3 = row groupId+8, cols 2 * threadInGroup, +1
//
// popc(q & t) does not depend on which bit of the descriptor goes to which k position, as long as A and B use
// the same assignment. So each lane takes the 4 consecutive 32-bit words [4 * threadInGroup, +4) of its
// descriptors with one 128-bit load, and uses words 0 and 1 in k-step 0, words 2 and 3 in k-step 1.

//
// Each block stages the train descriptors through shared memory in tiles of kTensorCoreTrainPerTile, double
// buffered with cp.async: while the warps work on one tile, the next one is being copied in. All warps of the
// block share each tile, and popc(t) is computed once per tile for the whole block.

//
// Each warp holds kTensorCoreTilesPerWarp query tiles of 16 queries in registers, so every train fragment it reads
// from shared memory feeds that many tensor core instructions.

constexpr unsigned int kTensorCoreQueriesPerTile = 16;
constexpr unsigned int kTensorCoreTilesPerWarp = 2;
constexpr unsigned int kTensorCoreQueriesPerWarp = kTensorCoreTilesPerWarp * kTensorCoreQueriesPerTile;
constexpr unsigned int kTensorCoreTrainPerStep = 8;
constexpr unsigned int kTensorCoreWarpsPerBlock = 8;
constexpr unsigned int kTensorCoreThreadsPerBlock = kTensorCoreWarpsPerBlock * 32;
constexpr unsigned int kTensorCoreQueriesPerBlock = kTensorCoreWarpsPerBlock * kTensorCoreQueriesPerWarp;
constexpr unsigned int kTensorCoreTrainPerTile = 128;
constexpr unsigned int kUint4PerDescriptor = kDescriptorBytes / sizeof(uint4);
constexpr unsigned int kFullWarpMask = 0xffffffffu;

static_assert(kBlockSize % kTensorCoreQueriesPerTile == 0,
              "a valid query count must fill whole query tiles of the tensor core kernel");
static_assert(kTensorCoreTrainPerTile % kBlockSize == 0, "a tile must hold a whole number of 32-descriptor blocks");

__device__ __forceinline__ void MmaAndPopc(int (&accumulator)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(accumulator[0]), "+r"(accumulator[1]), "+r"(accumulator[2]), "+r"(accumulator[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap(); // LaunchMatcher refuses to launch this kernel below compute capability 8.0.
#endif
}

__device__ __forceinline__ int PopcountWords(const uint4& words)
{
    return __popc(words.x) + __popc(words.y) + __popc(words.z) + __popc(words.w);
}

// Sum of `value` over the 4 lanes of a quad (lanes with the same groupId).
__device__ __forceinline__ int QuadSum(int value)
{
    value += __shfl_xor_sync(kFullWarpMask, value, 1);
    value += __shfl_xor_sync(kFullWarpMask, value, 2);
    return value;
}

// Keeps the smaller distance; on equal distances keeps the lower train index.
__device__ __forceinline__ void KeepBest(int distance, uint32_t index, int& bestDistance, uint32_t& bestIndex)
{
    if(distance < bestDistance || (distance == bestDistance && index < bestIndex))
    {
        bestDistance = distance;
        bestIndex = index;
    }
}

// Copies `count` descriptors starting at `source` to `destination` with cp.async, as one commit group.
__device__ __forceinline__ void LoadTrainTileAsync(uint4* destination, const uint4* source, unsigned int count)
{
    for(unsigned int i = threadIdx.x; i < count * kUint4PerDescriptor; i += blockDim.x)
    {
        __pipeline_memcpy_async(&destination[i], &source[i], sizeof(uint4));
    }
    __pipeline_commit();
}

// Each warp matches kTensorCoreQueriesPerWarp queries; a block covers kTensorCoreQueriesPerBlock queries. Requires
// queryCount to be a multiple of 16 and trainCount a multiple of 8. Query tiles past the last query are computed on
// zeros and not written; warps with no queries at all still help stage the train tiles.
__global__ void __launch_bounds__(kTensorCoreThreadsPerBlock) BinaryMatcherTensorCore(
    const uint4* __restrict__ queryDescriptors, const uint4* __restrict__ trainDescriptors,
    const size_t numberOfQueryDescriptors, const size_t numberOfTrainDescriptors,
    uint32_t* __restrict__ matches, uint16_t* __restrict__ distances)
{
    constexpr unsigned int kTiles = kTensorCoreTilesPerWarp;

    __shared__ uint4 trainTile[2][kTensorCoreTrainPerTile * kUint4PerDescriptor];
    __shared__ int trainPopcountTile[2][kTensorCoreTrainPerTile];

    const unsigned int lane = threadIdx.x % warpSize;
    const unsigned int groupId = lane / 4;
    const unsigned int threadInGroup = lane % 4;
    const size_t firstQuery =
        static_cast<size_t>(blockIdx.x) * kTensorCoreQueriesPerBlock + (threadIdx.x / warpSize) * kTensorCoreQueriesPerWarp;
    const bool warpHasQueries = firstQuery < numberOfQueryDescriptors;

    // Per query tile: rows groupId and groupId + 8, kept in registers for the whole train loop.
    uint32_t aStep0[kTiles][4];
    uint32_t aStep1[kTiles][4];
    int queryPopcountLow[kTiles];
    int queryPopcountHigh[kTiles];

    // Inside the loop, rank train descriptors by popc(t) - 2 * popc(q & t): popc(q) is the same for every train
    // descriptor of a query, so it is added once after the loop. Each lane sees its train indices in increasing
    // order (column 0 before column 1, then the next step and tile), so a strict "<" keeps the lowest index on ties.
    int bestPartialLow[kTiles];
    int bestPartialHigh[kTiles];
    uint32_t bestIndexLow[kTiles];
    uint32_t bestIndexHigh[kTiles];

#pragma unroll
    for(unsigned int t = 0; t < kTiles; ++t)
    {
        const size_t tileFirstQuery = firstQuery + t * kTensorCoreQueriesPerTile;
        uint4 queryLow = make_uint4(0, 0, 0, 0);
        uint4 queryHigh = make_uint4(0, 0, 0, 0);
        if(tileFirstQuery < numberOfQueryDescriptors)
        {
            queryLow = queryDescriptors[(tileFirstQuery + groupId) * kUint4PerDescriptor + threadInGroup];
            queryHigh = queryDescriptors[(tileFirstQuery + groupId + 8) * kUint4PerDescriptor + threadInGroup];
        }
        aStep0[t][0] = queryLow.x;  aStep0[t][1] = queryHigh.x;  aStep0[t][2] = queryLow.y;  aStep0[t][3] = queryHigh.y;
        aStep1[t][0] = queryLow.z;  aStep1[t][1] = queryHigh.z;  aStep1[t][2] = queryLow.w;  aStep1[t][3] = queryHigh.w;
        queryPopcountLow[t] = QuadSum(PopcountWords(queryLow));
        queryPopcountHigh[t] = QuadSum(PopcountWords(queryHigh));

        bestPartialLow[t] = INT_MAX;
        bestPartialHigh[t] = INT_MAX;
        bestIndexLow[t] = 0;
        bestIndexHigh[t] = 0;
    }

    const size_t tileCount = (numberOfTrainDescriptors + kTensorCoreTrainPerTile - 1) / kTensorCoreTrainPerTile;
    auto tileSize = [&](size_t tile) {
        return static_cast<unsigned int>(
            min(static_cast<size_t>(kTensorCoreTrainPerTile), numberOfTrainDescriptors - tile * kTensorCoreTrainPerTile));
    };

    LoadTrainTileAsync(trainTile[0], trainDescriptors, tileSize(0));

    for(size_t tile = 0; tile < tileCount; ++tile)
    {
        const unsigned int buffer = tile % 2;
        const unsigned int descriptorsInTile = tileSize(tile);

        // Wait for this tile's copy. The barrier also guarantees every warp has finished the previous tile, so
        // the other buffer is free for the next copy.
        __pipeline_wait_prior(0);
        __syncthreads();

        if(tile + 1 < tileCount)
        {
            LoadTrainTileAsync(trainTile[buffer ^ 1],
                               trainDescriptors + (tile + 1) * kTensorCoreTrainPerTile * kUint4PerDescriptor,
                               tileSize(tile + 1));
        }

        for(unsigned int descriptor = threadIdx.x; descriptor < descriptorsInTile; descriptor += blockDim.x)
        {
            const uint4* words = &trainTile[buffer][descriptor * kUint4PerDescriptor];
            trainPopcountTile[buffer][descriptor] =
                PopcountWords(words[0]) + PopcountWords(words[1]) + PopcountWords(words[2]) + PopcountWords(words[3]);
        }
        __syncthreads();

        if(warpHasQueries)
        {
            const uint4* tileLane = &trainTile[buffer][groupId * kUint4PerDescriptor + threadInGroup];
            const int* tilePopcount = &trainPopcountTile[buffer][2 * threadInGroup];
            uint32_t index0 = static_cast<uint32_t>(tile * kTensorCoreTrainPerTile) + 2 * threadInGroup;

#pragma unroll 2
            for(unsigned int step = 0; step < descriptorsInTile; step += kTensorCoreTrainPerStep)
            {
                // Train column groupId of this step: the warp reads 512 consecutive bytes, without bank conflicts.
                const uint4 train = tileLane[step * kUint4PerDescriptor];
                const uint32_t bStep0[2] = {train.x, train.y};
                const uint32_t bStep1[2] = {train.z, train.w};
                const int trainPopcount0 = tilePopcount[step];
                const int trainPopcount1 = tilePopcount[step + 1];

#pragma unroll
                for(unsigned int t = 0; t < kTiles; ++t)
                {
                    int andPopcount[4] = {0, 0, 0, 0};
                    MmaAndPopc(andPopcount, aStep0[t], bStep0);
                    MmaAndPopc(andPopcount, aStep1[t], bStep1);

                    const int partialLow0 = trainPopcount0 - 2 * andPopcount[0];
                    const int partialLow1 = trainPopcount1 - 2 * andPopcount[1];
                    const int partialHigh0 = trainPopcount0 - 2 * andPopcount[2];
                    const int partialHigh1 = trainPopcount1 - 2 * andPopcount[3];

                    if(partialLow0 < bestPartialLow[t]) { bestPartialLow[t] = partialLow0; bestIndexLow[t] = index0; }
                    if(partialLow1 < bestPartialLow[t]) { bestPartialLow[t] = partialLow1; bestIndexLow[t] = index0 + 1; }
                    if(partialHigh0 < bestPartialHigh[t]) { bestPartialHigh[t] = partialHigh0; bestIndexHigh[t] = index0; }
                    if(partialHigh1 < bestPartialHigh[t]) { bestPartialHigh[t] = partialHigh1; bestIndexHigh[t] = index0 + 1; }
                }

                index0 += kTensorCoreTrainPerStep;
            }
        }
    }

    if(!warpHasQueries)
    {
        return;
    }

#pragma unroll
    for(unsigned int t = 0; t < kTiles; ++t)
    {
        int bestDistanceLow = queryPopcountLow[t] + bestPartialLow[t];
        int bestDistanceHigh = queryPopcountHigh[t] + bestPartialHigh[t];
        uint32_t indexLow = bestIndexLow[t];
        uint32_t indexHigh = bestIndexHigh[t];

        // Combine the 4 lanes of the quad, which saw different train columns of the same two queries.
        for(unsigned int offset = 1; offset < 4; offset *= 2)
        {
            KeepBest(__shfl_xor_sync(kFullWarpMask, bestDistanceLow, offset),
                     __shfl_xor_sync(kFullWarpMask, indexLow, offset), bestDistanceLow, indexLow);
            KeepBest(__shfl_xor_sync(kFullWarpMask, bestDistanceHigh, offset),
                     __shfl_xor_sync(kFullWarpMask, indexHigh, offset), bestDistanceHigh, indexHigh);
        }

        const size_t tileFirstQuery = firstQuery + t * kTensorCoreQueriesPerTile;
        if(threadInGroup == 0 && tileFirstQuery < numberOfQueryDescriptors)
        {
            matches[tileFirstQuery + groupId] = indexLow;
            distances[tileFirstQuery + groupId] = static_cast<uint16_t>(bestDistanceLow);
            matches[tileFirstQuery + groupId + 8] = indexHigh;
            distances[tileFirstQuery + groupId + 8] = static_cast<uint16_t>(bestDistanceHigh);
        }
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
        case MatcherKernel::TensorCore: return "TensorCore";
    }
    return "Unknown";
}

bool IsKernelSupported(MatcherKernel kernel)
{
    if(kernel != MatcherKernel::TensorCore)
    {
        return true;
    }

    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major >= 8;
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

    if(!IsKernelSupported(kernel))
    {
        throw std::runtime_error(std::string(ToString(kernel)) + " needs a GPU with compute capability 8.0 or newer");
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
        case MatcherKernel::TensorCore:
        {
            // The kernel reads descriptors with 128-bit loads.
            if(reinterpret_cast<uintptr_t>(queryDescriptors) % sizeof(uint4) != 0 ||
               reinterpret_cast<uintptr_t>(trainDescriptors) % sizeof(uint4) != 0)
            {
                throw std::invalid_argument("TensorCore kernel needs 16-byte aligned descriptor buffers");
            }
            const dim3 tensorCoreGrid(
                static_cast<unsigned int>((queryCount + kTensorCoreQueriesPerBlock - 1) / kTensorCoreQueriesPerBlock));
            BinaryMatcherTensorCore<<<tensorCoreGrid, kTensorCoreThreadsPerBlock>>>(
                reinterpret_cast<const uint4*>(queryDescriptors), reinterpret_cast<const uint4*>(trainDescriptors),
                queryCount, trainCount, matches, distances);
            break;
        }
        default:
            throw std::invalid_argument("Unknown matcher kernel");
    }

    CUDA_CHECK(cudaGetLastError());
}

} // namespace binmatch
