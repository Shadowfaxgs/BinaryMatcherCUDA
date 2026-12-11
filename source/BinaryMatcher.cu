#include <stdint.h>
#include <limits>
#include <iostream>
#include <iomanip>

#include <cstring>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv5/opencv2/cudafeatures2d.hpp>
#include <opencv2/core/cuda.hpp>

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

static constexpr size_t BLOCK_SIZE = 32;
static constexpr size_t WORDS_IN_DESCRIPTOR = 8;
static constexpr size_t SH_MEM_NUM_BLKS_32_BITS = 16;
static constexpr size_t SH_MEM_NUM_BLKS_64_BITS = 8;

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

static void PrintUsage(const char* programName)
{
    std::cerr << "Usage: " << programName << " [N]\n"
              << "       " << programName << " --header\n"
              << "  N: number of query and train descriptors, a positive multiple of " << BLOCK_SIZE
              << " (default 160000)\n"
              << "  --header: print the table header and exit\n";
}

static void PrintHeader()
{
    std::cout << "| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | OpenCV GPU (ms) "
                 "| Mismatches naive / shared / 64 / 64 opt. |\n"
              << "|---|---|---|---|---|---|---|" << std::endl;
}

int main(int argc, char** argv)
{
    size_t numberOfDescriptors = 160000;

    if(argc > 2)
    {
        PrintUsage(argv[0]);
        return 1;
    }

    if(argc == 2)
    {
        const std::string argument = argv[1];

        if(argument == "--header")
        {
            PrintHeader();
            return 0;
        }

        size_t parsedLength = 0;
        try
        {
            numberOfDescriptors = std::stoull(argument, &parsedLength);
        }
        catch(const std::exception&)
        {
            parsedLength = 0;
        }

        if(parsedLength == 0 || parsedLength != argument.size() || argument[0] == '-' ||
           numberOfDescriptors == 0 || numberOfDescriptors % BLOCK_SIZE != 0)
        {
            std::cerr << "Invalid N: " << argument << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    const size_t countOfQueryDescriptors = numberOfDescriptors;
    const size_t countOfTrainDescriptors = numberOfDescriptors;
    const size_t descriptorSizeUint64 = 8;
    const size_t sizeOfOneDescriptor = descriptorSizeUint64 * sizeof(uint64_t);
    const size_t numberOfRuns = 10;

    uint64_t* queryDescriptors = new uint64_t[countOfQueryDescriptors * descriptorSizeUint64];
    uint64_t* trainDescriptors = new uint64_t[countOfTrainDescriptors * descriptorSizeUint64];

    uint32_t* matchesNaive = new uint32_t[countOfQueryDescriptors];
    uint32_t* matchesSharedMem = new uint32_t[countOfQueryDescriptors];
    uint32_t* matchesSharedMem64Bit = new uint32_t[countOfQueryDescriptors];
    uint32_t* matchesSharedMem64BitOptimized = new uint32_t[countOfQueryDescriptors];

    uint16_t* distancesNaive = new uint16_t[countOfQueryDescriptors];
    uint16_t* distancesSharedMem = new uint16_t[countOfQueryDescriptors];
    uint16_t* distancesSharedMem64Bit = new uint16_t[countOfQueryDescriptors];
    uint16_t* distancesSharedMem64BitOptimized = new uint16_t[countOfQueryDescriptors];

    // Fill in descriptors
    srand(36);
    for (size_t i = 0; i < sizeOfOneDescriptor * countOfQueryDescriptors; ++i)
    {
		reinterpret_cast<uint8_t*>(queryDescriptors)[i] = static_cast<uint8_t>(rand());
    }
    for (size_t i = 0; i < sizeOfOneDescriptor * countOfTrainDescriptors; ++i)
    {
		reinterpret_cast<uint8_t*>(trainDescriptors)[i] = static_cast<uint8_t>(rand());
    }
    
    uint64_t* deviceQueryDescriptors;
    uint64_t* deviceTrainDescriptors;
    uint32_t* deviceMatches;
    uint16_t* deviceDistances;
    cudaMalloc(&deviceQueryDescriptors, countOfQueryDescriptors * sizeOfOneDescriptor);
    cudaMalloc(&deviceTrainDescriptors, countOfTrainDescriptors * sizeOfOneDescriptor);
    cudaMalloc(&deviceMatches, countOfQueryDescriptors * sizeof(uint32_t));
    cudaMalloc(&deviceDistances, countOfQueryDescriptors * sizeof(uint16_t));

    cudaMemcpy(deviceQueryDescriptors, queryDescriptors, countOfQueryDescriptors * sizeOfOneDescriptor, cudaMemcpyHostToDevice);
    cudaMemcpy(deviceTrainDescriptors, trainDescriptors, countOfTrainDescriptors * sizeOfOneDescriptor, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds = 0;
    float naiveMs = 0;
    float sharedMemMs = 0;
    float sharedMem64BitMs = 0;
    float sharedMem64BitOptimizedMs = 0;
    float openCVGPUMs = 0;

    // Run the naive kernel
    // Warm-up
    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherNaive<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(start);

    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherNaive<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    naiveMs = milliseconds / numberOfRuns;

    cudaMemcpy(matchesNaive, deviceMatches, countOfQueryDescriptors * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(distancesNaive, deviceDistances, countOfQueryDescriptors * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // Run the kernel with shared memory usage
    cudaMemset(deviceMatches, 0, countOfQueryDescriptors * sizeof(uint32_t));
    cudaMemset(deviceDistances, 0, countOfQueryDescriptors * sizeof(uint16_t));

    // Warm-up
    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (reinterpret_cast<uint32_t*>(deviceQueryDescriptors), reinterpret_cast<uint32_t*>(deviceTrainDescriptors), countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(start);

    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (reinterpret_cast<uint32_t*>(deviceQueryDescriptors), reinterpret_cast<uint32_t*>(deviceTrainDescriptors), countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    sharedMemMs = milliseconds / numberOfRuns;

    cudaMemcpy(matchesSharedMem, deviceMatches, countOfQueryDescriptors * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(distancesSharedMem, deviceDistances, countOfQueryDescriptors * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // Run the kernel with shared memory usage and 64-bit computation
    cudaMemset(deviceMatches, 0, countOfQueryDescriptors * sizeof(uint32_t));
    cudaMemset(deviceDistances, 0, countOfQueryDescriptors * sizeof(uint16_t));

    // Warm-up
    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem64Bit<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(start);

    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem64Bit<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    sharedMem64BitMs = milliseconds / numberOfRuns;

    cudaMemcpy(matchesSharedMem64Bit, deviceMatches, countOfQueryDescriptors * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(distancesSharedMem64Bit, deviceDistances, countOfQueryDescriptors * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // Run the kernel with shared memory usage and 64-bit computation and memory optimization
    cudaMemset(deviceMatches, 0, countOfQueryDescriptors * sizeof(uint32_t));
    cudaMemset(deviceDistances, 0, countOfQueryDescriptors * sizeof(uint16_t));

    // Warm-up
    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem64BitOptimized<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(start);

    for(size_t i = 0; i < numberOfRuns; i++)
    {
        BinaryMatcherWithSharedMem64BitOptimized<<<(countOfQueryDescriptors/BLOCK_SIZE) + 1, BLOCK_SIZE>>> (deviceQueryDescriptors, deviceTrainDescriptors, countOfQueryDescriptors, countOfTrainDescriptors, deviceMatches, deviceDistances);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    sharedMem64BitOptimizedMs = milliseconds / numberOfRuns;

    cudaMemcpy(matchesSharedMem64BitOptimized, deviceMatches, countOfQueryDescriptors * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(distancesSharedMem64BitOptimized, deviceDistances, countOfQueryDescriptors * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // Run OpenCV based matcher
    cv::Ptr<cv::cuda::DescriptorMatcher> openCVGPUMatcher = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_HAMMING);
    cv::Ptr<cv::DescriptorMatcher> openCVMatcher = cv::DescriptorMatcher::create(cv::DescriptorMatcher::MatcherType::BRUTEFORCE_HAMMING);

    cv::cuda::GpuMat queryGPUMat(countOfQueryDescriptors, sizeOfOneDescriptor, CV_8U, deviceQueryDescriptors);
    cv::cuda::GpuMat trainGPUMat(countOfTrainDescriptors, sizeOfOneDescriptor, CV_8U, deviceTrainDescriptors);
    cv::Mat queryMat(countOfQueryDescriptors, sizeOfOneDescriptor, CV_8U, queryDescriptors);
    cv::Mat trainMat(countOfTrainDescriptors, sizeOfOneDescriptor, CV_8U, trainDescriptors);
    std::vector<cv::DMatch> openCVGPUMatches;
    std::vector<cv::DMatch> openCVCPUMatches;
    cv::cuda::GpuMat openCVGPUMatchesDevice;

    // Warm-up
    for(size_t i = 0; i < numberOfRuns; i++)
    {
        openCVGPUMatcher->matchAsync(queryGPUMat, trainGPUMat, openCVGPUMatchesDevice);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(start);

    for(size_t i = 0; i < numberOfRuns; i++)
    {
        openCVGPUMatcher->matchAsync(queryGPUMat, trainGPUMat, openCVGPUMatchesDevice);
        cudaDeviceSynchronize();
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    openCVGPUMs = milliseconds / numberOfRuns;

    openCVGPUMatcher->matchConvert(openCVGPUMatchesDevice, openCVGPUMatches);

    openCVMatcher->match(queryMat, trainMat, openCVCPUMatches);

    // Compare results with ground-truth
    size_t mismatchesNaive = 0;
    size_t mismatchesSharedMem = 0;
    size_t mismatchesSharedMem64Bit = 0;
    size_t mismatchesSharedMem64BitOptimized = 0;

    for(size_t i = 0; i < countOfQueryDescriptors; i++)
    {
        const uint32_t expected = static_cast<uint32_t>(openCVCPUMatches[i].trainIdx);

        if(matchesNaive[i] != expected) mismatchesNaive++;
        if(matchesSharedMem[i] != expected) mismatchesSharedMem++;
        if(matchesSharedMem64Bit[i] != expected) mismatchesSharedMem64Bit++;
        if(matchesSharedMem64BitOptimized[i] != expected) mismatchesSharedMem64BitOptimized++;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "| " << countOfQueryDescriptors
              << " | " << naiveMs
              << " | " << sharedMemMs
              << " | " << sharedMem64BitMs
              << " | " << sharedMem64BitOptimizedMs
              << " | " << openCVGPUMs
              << " | " << mismatchesNaive << " / " << mismatchesSharedMem
              << " / " << mismatchesSharedMem64Bit << " / " << mismatchesSharedMem64BitOptimized
              << " |" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(deviceQueryDescriptors);
    cudaFree(deviceTrainDescriptors);
    cudaFree(deviceMatches);
    cudaFree(deviceDistances);

    delete[] queryDescriptors;
    delete[] trainDescriptors;
    
    delete[] matchesNaive;
    delete[] matchesSharedMem;
    delete[] matchesSharedMem64Bit;
    delete[] matchesSharedMem64BitOptimized;

    delete[] distancesNaive;
    delete[] distancesSharedMem;
    delete[] distancesSharedMem64Bit;
    delete[] distancesSharedMem64BitOptimized;
    
    return 0;
}
