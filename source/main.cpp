#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/features.hpp>

#include "Benchmark.h"
#include "BinaryMatcher.h"
#include "CudaUtils.h"
#include "Descriptors.h"

namespace
{

constexpr size_t kDefaultDescriptorCount = 160000;
constexpr size_t kWarmUpRuns = 10;
constexpr size_t kTimedRuns = 10;
constexpr uint64_t kQuerySeed = 36;
constexpr uint64_t kTrainSeed = 37;

struct BenchmarkRow
{
    size_t descriptorCount = 0;
    std::vector<float> kernelMs;          // one entry per kernel, in kAllMatcherKernels order
    std::vector<size_t> kernelMismatches; // same order
    float openCVGpuMs = 0;
};

void PrintUsage(const char* programName)
{
    std::cerr << "Usage: " << programName << " [N]\n"
              << "       " << programName << " --header\n"
              << "  N: number of query and train descriptors, a positive multiple of " << binmatch::kBlockSize
              << " (default " << kDefaultDescriptorCount << ")\n"
              << "  --header: print the table header and exit\n";
}

void PrintHeader()
{
    std::cout << "| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | OpenCV GPU (ms) "
                 "| Mismatches naive / shared / 64 / 64 opt. |\n"
              << "|---|---|---|---|---|---|---|" << std::endl;
}

void PrintRow(const BenchmarkRow& row)
{
    std::cout << std::fixed << std::setprecision(2) << "| " << row.descriptorCount;
    for(float milliseconds : row.kernelMs)
    {
        std::cout << " | " << milliseconds;
    }
    std::cout << " | " << row.openCVGpuMs << " | ";
    for(size_t i = 0; i < row.kernelMismatches.size(); ++i)
    {
        std::cout << (i == 0 ? "" : " / ") << row.kernelMismatches[i];
    }
    std::cout << " |" << std::endl;
}

// Parses N. Throws std::invalid_argument if it is not a positive multiple of the block size.
size_t ParseDescriptorCount(const std::string& argument)
{
    size_t parsedLength = 0;
    size_t count = 0;
    try
    {
        count = std::stoull(argument, &parsedLength);
    }
    catch(const std::exception&)
    {
        parsedLength = 0;
    }

    if(parsedLength == 0 || parsedLength != argument.size() || argument[0] == '-' ||
       !binmatch::IsValidDescriptorCount(count))
    {
        throw std::invalid_argument("Invalid N: " + argument);
    }
    return count;
}

// Wraps a host descriptor buffer as an N x 64 byte matrix, without copying.
cv::Mat AsMat(std::vector<uint64_t>& descriptors)
{
    return cv::Mat(static_cast<int>(descriptors.size() / binmatch::kWordsPerDescriptor),
                   static_cast<int>(binmatch::kDescriptorBytes), CV_8U, descriptors.data());
}

cv::cuda::GpuMat AsGpuMat(binmatch::DeviceBuffer<uint64_t>& descriptors)
{
    return cv::cuda::GpuMat(static_cast<int>(descriptors.Size() / binmatch::kWordsPerDescriptor),
                            static_cast<int>(binmatch::kDescriptorBytes), CV_8U, descriptors.Data());
}

BenchmarkRow RunBenchmark(size_t descriptorCount)
{
    std::vector<uint64_t> queryDescriptors = binmatch::GenerateRandomDescriptors(descriptorCount, kQuerySeed);
    std::vector<uint64_t> trainDescriptors = binmatch::GenerateRandomDescriptors(descriptorCount, kTrainSeed);

    binmatch::DeviceBuffer<uint64_t> deviceQuery(queryDescriptors);
    binmatch::DeviceBuffer<uint64_t> deviceTrain(trainDescriptors);
    binmatch::DeviceBuffer<uint32_t> deviceMatches(descriptorCount);
    binmatch::DeviceBuffer<uint16_t> deviceDistances(descriptorCount);

    // Ground truth from OpenCV's CPU matcher.
    std::vector<cv::DMatch> expectedMatches;
    cv::BFMatcher(cv::NORM_HAMMING).match(AsMat(queryDescriptors), AsMat(trainDescriptors), expectedMatches);

    BenchmarkRow row;
    row.descriptorCount = descriptorCount;

    for(binmatch::MatcherKernel kernel : binmatch::kAllMatcherKernels)
    {
        deviceMatches.Clear();
        deviceDistances.Clear();

        row.kernelMs.push_back(binmatch::AverageRunTimeMs(
            [&] {
                binmatch::LaunchMatcher(kernel, deviceQuery.Data(), descriptorCount, deviceTrain.Data(),
                                        descriptorCount, deviceMatches.Data(), deviceDistances.Data());
            },
            kWarmUpRuns, kTimedRuns));

        const std::vector<uint32_t> matches = deviceMatches.ToHost();
        size_t mismatches = 0;
        for(size_t i = 0; i < descriptorCount; ++i)
        {
            if(matches[i] != static_cast<uint32_t>(expectedMatches[i].trainIdx))
            {
                ++mismatches;
            }
        }
        row.kernelMismatches.push_back(mismatches);
    }

    // OpenCV's CUDA matcher, timing matchAsync only (no download or matchConvert).
    cv::Ptr<cv::cuda::DescriptorMatcher> openCVGpuMatcher = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_HAMMING);
    const cv::cuda::GpuMat queryGpuMat = AsGpuMat(deviceQuery);
    const cv::cuda::GpuMat trainGpuMat = AsGpuMat(deviceTrain);
    cv::cuda::GpuMat openCVGpuMatches;

    row.openCVGpuMs = binmatch::AverageRunTimeMs(
        [&] { openCVGpuMatcher->matchAsync(queryGpuMat, trainGpuMat, openCVGpuMatches); },
        kWarmUpRuns, kTimedRuns);

    return row;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc > 2)
    {
        PrintUsage(argv[0]);
        return 1;
    }

    size_t descriptorCount = kDefaultDescriptorCount;
    if(argc == 2)
    {
        const std::string argument = argv[1];
        if(argument == "--header")
        {
            PrintHeader();
            return 0;
        }

        try
        {
            descriptorCount = ParseDescriptorCount(argument);
        }
        catch(const std::invalid_argument& error)
        {
            std::cerr << error.what() << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    try
    {
        PrintRow(RunBenchmark(descriptorCount));
    }
    catch(const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
