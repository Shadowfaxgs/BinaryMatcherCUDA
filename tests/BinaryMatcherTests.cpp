#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "BinaryMatcher.h"
#include "CpuMatcher.h"
#include "CudaUtils.h"
#include "Descriptors.h"

namespace binmatch
{

// Lets GoogleTest print kernels by name in test output and ctest names.
void PrintTo(MatcherKernel kernel, std::ostream* os)
{
    *os << ToString(kernel);
}

namespace
{

// ---------------------------------------------------------------------------------------------------------------
// CPU reference matcher

TEST(HammingDistanceTest, IdenticalDescriptorsHaveZeroDistance)
{
    const std::vector<uint64_t> descriptor = GenerateRandomDescriptors(1, 1);
    EXPECT_EQ(HammingDistance(descriptor.data(), descriptor.data()), 0);
}

TEST(HammingDistanceTest, CountsDifferingBitsAcrossAllWords)
{
    std::vector<uint64_t> a(kWordsPerDescriptor, 0);
    std::vector<uint64_t> b(kWordsPerDescriptor, 0);
    b[0] = 0b1011;              // 3 bits
    b[kWordsPerDescriptor - 1] = 1ULL << 63; // 1 bit
    EXPECT_EQ(HammingDistance(a.data(), b.data()), 4);
}

TEST(HammingDistanceTest, ComplementHasMaximumDistance)
{
    std::vector<uint64_t> a(kWordsPerDescriptor, 0);
    std::vector<uint64_t> b(kWordsPerDescriptor, ~0ULL);
    EXPECT_EQ(HammingDistance(a.data(), b.data()), kWordsPerDescriptor * 64);
}

TEST(MatchOnCpuTest, FindsExactCopyOfQueryInTrainSet)
{
    std::vector<uint64_t> train = GenerateRandomDescriptors(10, 2);
    std::vector<uint64_t> query(train.begin() + 7 * kWordsPerDescriptor, train.begin() + 8 * kWordsPerDescriptor);

    const std::vector<Match> matches = MatchOnCpu(query, train);

    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].trainIndex, 7u);
    EXPECT_EQ(matches[0].distance, 0);
}

TEST(MatchOnCpuTest, TiesGoToLowestTrainIndex)
{
    std::vector<uint64_t> query(kWordsPerDescriptor, 0);
    std::vector<uint64_t> train(3 * kWordsPerDescriptor, 0);
    train[0 * kWordsPerDescriptor] = 0b11; // distance 2
    train[1 * kWordsPerDescriptor] = 0b01; // distance 1
    train[2 * kWordsPerDescriptor] = 0b10; // distance 1, later index

    const std::vector<Match> matches = MatchOnCpu(query, train);

    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].trainIndex, 1u);
    EXPECT_EQ(matches[0].distance, 1);
}

TEST(MatchOnCpuTest, RejectsPartialDescriptors)
{
    std::vector<uint64_t> query(kWordsPerDescriptor + 1, 0);
    std::vector<uint64_t> train(kWordsPerDescriptor, 0);
    EXPECT_THROW(MatchOnCpu(query, train), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------------------------
// CUDA kernels

std::vector<Match> MatchOnGpu(MatcherKernel kernel,
                              const std::vector<uint64_t>& queryDescriptors,
                              const std::vector<uint64_t>& trainDescriptors)
{
    const size_t queryCount = queryDescriptors.size() / kWordsPerDescriptor;
    const size_t trainCount = trainDescriptors.size() / kWordsPerDescriptor;

    DeviceBuffer<uint64_t> deviceQuery(queryDescriptors);
    DeviceBuffer<uint64_t> deviceTrain(trainDescriptors);
    DeviceBuffer<uint32_t> deviceMatches(queryCount);
    DeviceBuffer<uint16_t> deviceDistances(queryCount);

    LaunchMatcher(kernel, deviceQuery.Data(), queryCount, deviceTrain.Data(), trainCount,
                  deviceMatches.Data(), deviceDistances.Data());
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<uint32_t> indices = deviceMatches.ToHost();
    const std::vector<uint16_t> distances = deviceDistances.ToHost();

    std::vector<Match> matches(queryCount);
    for(size_t i = 0; i < queryCount; ++i)
    {
        matches[i] = {indices[i], distances[i]};
    }
    return matches;
}

void ExpectSameMatches(const std::vector<Match>& actual, const std::vector<Match>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for(size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_EQ(actual[i].trainIndex, expected[i].trainIndex) << "query " << i;
        EXPECT_EQ(actual[i].distance, expected[i].distance) << "query " << i;
    }
}

// Parameters: kernel, query count, train count.
class MatcherKernelTest : public ::testing::TestWithParam<std::tuple<MatcherKernel, size_t, size_t>>
{
protected:
    void SetUp() override
    {
        if(!IsKernelSupported(std::get<0>(GetParam())))
        {
            GTEST_SKIP() << ToString(std::get<0>(GetParam())) << " is not supported on this GPU";
        }
    }
};

TEST_P(MatcherKernelTest, MatchesCpuReferenceOnRandomDescriptors)
{
    const MatcherKernel kernel = std::get<0>(GetParam());
    const std::vector<uint64_t> query = GenerateRandomDescriptors(std::get<1>(GetParam()), 100);
    const std::vector<uint64_t> train = GenerateRandomDescriptors(std::get<2>(GetParam()), 200);

    ExpectSameMatches(MatchOnGpu(kernel, query, train), MatchOnCpu(query, train));
}

TEST_P(MatcherKernelTest, FindsPlantedExactMatches)
{
    const MatcherKernel kernel = std::get<0>(GetParam());
    const size_t queryCount = std::get<1>(GetParam());
    const size_t trainCount = std::get<2>(GetParam());

    // Every query is an exact copy of a train descriptor, spread over the train set so that matches land in
    // different shared-memory tiles.
    const std::vector<uint64_t> train = GenerateRandomDescriptors(trainCount, 300);
    std::vector<uint64_t> query;
    std::vector<uint32_t> plantedIndex;
    for(size_t i = 0; i < queryCount; ++i)
    {
        const size_t trainIndex = (i * 7919) % trainCount;
        plantedIndex.push_back(static_cast<uint32_t>(trainIndex));
        query.insert(query.end(), train.begin() + trainIndex * kWordsPerDescriptor,
                     train.begin() + (trainIndex + 1) * kWordsPerDescriptor);
    }

    const std::vector<Match> matches = MatchOnGpu(kernel, query, train);

    for(size_t i = 0; i < queryCount; ++i)
    {
        EXPECT_EQ(matches[i].distance, 0) << "query " << i;
        EXPECT_EQ(matches[i].trainIndex, plantedIndex[i]) << "query " << i;
    }
}

TEST_P(MatcherKernelTest, TiesGoToLowestTrainIndex)
{
    const MatcherKernel kernel = std::get<0>(GetParam());
    const size_t queryCount = std::get<1>(GetParam());
    const size_t trainCount = std::get<2>(GetParam());

    // All train descriptors are identical, so every train index ties.
    const std::vector<uint64_t> query = GenerateRandomDescriptors(queryCount, 400);
    const std::vector<uint64_t> oneTrain = GenerateRandomDescriptors(1, 500);
    std::vector<uint64_t> train;
    for(size_t i = 0; i < trainCount; ++i)
    {
        train.insert(train.end(), oneTrain.begin(), oneTrain.end());
    }

    const std::vector<Match> matches = MatchOnGpu(kernel, query, train);

    for(size_t i = 0; i < queryCount; ++i)
    {
        EXPECT_EQ(matches[i].trainIndex, 0u) << "query " << i;
    }
}

TEST_P(MatcherKernelTest, HandlesMinimumAndMaximumDistances)
{
    const MatcherKernel kernel = std::get<0>(GetParam());
    const size_t queryCount = std::get<1>(GetParam());
    const size_t trainCount = std::get<2>(GetParam());

    // Queries alternate between all-zero and all-one descriptors. The train set holds only all-zero descriptors,
    // except the last one, which is all ones. So all-zero queries match train 0 at distance 0, and all-one
    // queries match the last train descriptor at distance 0, while every other train is at the maximum, 512.
    std::vector<uint64_t> query;
    for(size_t i = 0; i < queryCount; ++i)
    {
        query.insert(query.end(), kWordsPerDescriptor, i % 2 == 0 ? 0 : ~0ULL);
    }
    std::vector<uint64_t> train(trainCount * kWordsPerDescriptor, 0);
    std::fill(train.end() - kWordsPerDescriptor, train.end(), ~0ULL);

    ExpectSameMatches(MatchOnGpu(kernel, query, train), MatchOnCpu(query, train));

    // With only all-zero train descriptors, all-one queries are at the maximum distance from everything.
    std::fill(train.begin(), train.end(), 0);
    const std::vector<Match> matches = MatchOnGpu(kernel, query, train);
    for(size_t i = 1; i < queryCount; i += 2)
    {
        EXPECT_EQ(matches[i].distance, kWordsPerDescriptor * 64) << "query " << i;
        EXPECT_EQ(matches[i].trainIndex, 0u) << "query " << i;
    }
}

std::string KernelTestName(const ::testing::TestParamInfo<MatcherKernelTest::ParamType>& info)
{
    return std::string(ToString(std::get<0>(info.param))) + "_Q" + std::to_string(std::get<1>(info.param)) +
           "_T" + std::to_string(std::get<2>(info.param));
}

INSTANTIATE_TEST_SUITE_P(AllKernels, MatcherKernelTest,
                         ::testing::Combine(::testing::ValuesIn(kAllMatcherKernels),
                                            // 160 = 128 + 32 gives the tensor core kernel a partial last
                                            // block (128 queries per block) and a partial last train tile.
                                            ::testing::Values<size_t>(kBlockSize, 4 * kBlockSize, 5 * kBlockSize),
                                            ::testing::Values<size_t>(kBlockSize, 5 * kBlockSize, 64 * kBlockSize)),
                         KernelTestName);

class LaunchMatcherValidationTest : public ::testing::TestWithParam<MatcherKernel>
{
};

TEST_P(LaunchMatcherValidationTest, RejectsCountsThatAreNotMultiplesOfBlockSize)
{
    const MatcherKernel kernel = GetParam();
    DeviceBuffer<uint64_t> descriptors(2 * kBlockSize * kWordsPerDescriptor);
    DeviceBuffer<uint32_t> matches(2 * kBlockSize);
    DeviceBuffer<uint16_t> distances(2 * kBlockSize);

    for(size_t badCount : {size_t{0}, size_t{1}, kBlockSize - 1, kBlockSize + 1})
    {
        EXPECT_THROW(LaunchMatcher(kernel, descriptors.Data(), badCount, descriptors.Data(), kBlockSize,
                                   matches.Data(), distances.Data()),
                     std::invalid_argument)
            << "query count " << badCount;
        EXPECT_THROW(LaunchMatcher(kernel, descriptors.Data(), kBlockSize, descriptors.Data(), badCount,
                                   matches.Data(), distances.Data()),
                     std::invalid_argument)
            << "train count " << badCount;
    }
}

TEST(TensorCoreKernelTest, RejectsMisalignedDescriptorBuffers)
{
    if(!IsKernelSupported(MatcherKernel::TensorCore))
    {
        GTEST_SKIP() << "TensorCore is not supported on this GPU";
    }

    DeviceBuffer<uint64_t> descriptors((kBlockSize + 1) * kWordsPerDescriptor);
    DeviceBuffer<uint32_t> matches(kBlockSize);
    DeviceBuffer<uint16_t> distances(kBlockSize);

    // One uint64_t in: 8-byte but not 16-byte aligned.
    const uint64_t* misaligned = descriptors.Data() + 1;
    EXPECT_THROW(LaunchMatcher(MatcherKernel::TensorCore, misaligned, kBlockSize, descriptors.Data(), kBlockSize,
                               matches.Data(), distances.Data()),
                 std::invalid_argument);
    EXPECT_THROW(LaunchMatcher(MatcherKernel::TensorCore, descriptors.Data(), kBlockSize, misaligned, kBlockSize,
                               matches.Data(), distances.Data()),
                 std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(AllKernels, LaunchMatcherValidationTest, ::testing::ValuesIn(kAllMatcherKernels),
                         [](const ::testing::TestParamInfo<MatcherKernel>& info) { return ToString(info.param); });

TEST(DescriptorCountTest, AcceptsOnlyPositiveMultiplesOfBlockSize)
{
    EXPECT_FALSE(IsValidDescriptorCount(0));
    EXPECT_FALSE(IsValidDescriptorCount(kBlockSize - 1));
    EXPECT_TRUE(IsValidDescriptorCount(kBlockSize));
    EXPECT_FALSE(IsValidDescriptorCount(kBlockSize + 1));
    EXPECT_TRUE(IsValidDescriptorCount(5000 * kBlockSize));
}

TEST(GenerateRandomDescriptorsTest, IsReproducibleForSameSeed)
{
    EXPECT_EQ(GenerateRandomDescriptors(4, 9), GenerateRandomDescriptors(4, 9));
    EXPECT_NE(GenerateRandomDescriptors(4, 9), GenerateRandomDescriptors(4, 10));
    EXPECT_EQ(GenerateRandomDescriptors(4, 9).size(), 4 * kWordsPerDescriptor);
}

} // namespace
} // namespace binmatch
