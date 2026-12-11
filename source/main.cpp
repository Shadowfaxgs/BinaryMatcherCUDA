#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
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

struct BenchmarkRow
{
    size_t descriptorCount = 0;
    // One entry per kernel, in kAllMatcherKernels order; empty for kernels this GPU cannot run.
    std::vector<std::optional<float>> kernelMs;
    std::vector<std::optional<size_t>> kernelMismatches;
    float openCVGpuMs = 0;
};

void PrintUsage(const char* programName)
{
    std::cerr << "Usage: " << programName << " [--seed S] [N]\n"
              << "       " << programName << " --header\n"
              << "  N: number of query and train descriptors, a positive multiple of " << binmatch::kBlockSize
              << " (default " << kDefaultDescriptorCount << ")\n"
              << "  --seed S: seed for the random descriptors, to reproduce an earlier run\n"
              << "            (default: a random seed, printed to stderr)\n"
              << "  --header: print the table header and exit\n";
}

void PrintHeader()
{
    std::cout << "| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | Tensor core (ms) "
                 "| OpenCV GPU (ms) | Mismatches naive / shared / 64 / 64 opt. / tensor |\n"
              << "|---|---|---|---|---|---|---|---|" << std::endl;
}

void PrintRow(const BenchmarkRow& row)
{
    std::cout << std::fixed << std::setprecision(2) << "| " << row.descriptorCount;
    for(const std::optional<float>& milliseconds : row.kernelMs)
    {
        std::cout << " | ";
        if(milliseconds) { std::cout << *milliseconds; } else { std::cout << "n/a"; }
    }
    std::cout << " | " << row.openCVGpuMs << " | ";
    for(size_t i = 0; i < row.kernelMismatches.size(); ++i)
    {
        std::cout << (i == 0 ? "" : " / ");
        if(row.kernelMismatches[i]) { std::cout << *row.kernelMismatches[i]; } else { std::cout << "n/a"; }
    }
    std::cout << " |" << std::endl;
}

// Parses a whole non-negative decimal number. Throws std::invalid_argument naming `what` otherwise.
uint64_t ParseUnsigned(const std::string& argument, const std::string& what)
{
    size_t parsedLength = 0;
    uint64_t value = 0;
    try
    {
        value = std::stoull(argument, &parsedLength);
    }
    catch(const std::exception&)
    {
        parsedLength = 0;
    }

    if(parsedLength == 0 || parsedLength != argument.size() || argument[0] == '-' || argument[0] == '+')
    {
        throw std::invalid_argument("Invalid " + what + ": " + argument);
    }
    return value;
}

// Parses N. Throws std::invalid_argument if it is not a positive multiple of the block size.
size_t ParseDescriptorCount(const std::string& argument)
{
    const uint64_t count = ParseUnsigned(argument, "N");
    if(!binmatch::IsValidDescriptorCount(count))
    {
        throw std::invalid_argument("Invalid N: " + argument);
    }
    return count;
}

uint64_t RandomSeed()
{
    std::random_device randomDevice;
    return (static_cast<uint64_t>(randomDevice()) << 32) | randomDevice();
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

BenchmarkRow RunBenchmark(size_t descriptorCount, uint64_t seed)
{
    // Derive independent query and train seeds from the one seed, so a single number reproduces the run.
    std::mt19937_64 seedGenerator(seed);
    const uint64_t querySeed = seedGenerator();
    const uint64_t trainSeed = seedGenerator();

    std::vector<uint64_t> queryDescriptors = binmatch::GenerateRandomDescriptors(descriptorCount, querySeed);
    std::vector<uint64_t> trainDescriptors = binmatch::GenerateRandomDescriptors(descriptorCount, trainSeed);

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
        if(!binmatch::IsKernelSupported(kernel))
        {
            std::cerr << binmatch::ToString(kernel) << " is not supported on this GPU, skipping it" << std::endl;
            row.kernelMs.emplace_back();
            row.kernelMismatches.emplace_back();
            continue;
        }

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
    size_t descriptorCount = kDefaultDescriptorCount;
    bool hasDescriptorCount = false;
    uint64_t seed = 0;
    bool hasSeed = false;

    try
    {
        for(int i = 1; i < argc; ++i)
        {
            const std::string argument = argv[i];
            if(argument == "--header" && argc == 2)
            {
                PrintHeader();
                return 0;
            }
            else if(argument == "--seed" && !hasSeed)
            {
                if(i + 1 >= argc)
                {
                    throw std::invalid_argument("--seed needs a value");
                }
                seed = ParseUnsigned(argv[++i], "seed");
                hasSeed = true;
            }
            else if(!hasDescriptorCount && (argument.empty() || argument[0] != '-'))
            {
                descriptorCount = ParseDescriptorCount(argument);
                hasDescriptorCount = true;
            }
            else
            {
                throw std::invalid_argument("Unexpected argument: " + argument);
            }
        }
    }
    catch(const std::invalid_argument& error)
    {
        std::cerr << error.what() << "\n";
        PrintUsage(argv[0]);
        return 1;
    }

    if(!hasSeed)
    {
        seed = RandomSeed();
    }
    std::cerr << "N = " << descriptorCount << ", seed = " << seed << std::endl;

    try
    {
        PrintRow(RunBenchmark(descriptorCount, seed));
    }
    catch(const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
