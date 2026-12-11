#include "Benchmark.h"

#include <stdexcept>

#include "CudaUtils.h"

namespace binmatch
{

float AverageRunTimeMs(const std::function<void()>& run, size_t warmUpRuns, size_t timedRuns)
{
    if(timedRuns == 0)
    {
        throw std::invalid_argument("AverageRunTimeMs: timedRuns must be positive");
    }

    for(size_t i = 0; i < warmUpRuns; ++i)
    {
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CudaEvent start;
    CudaEvent stop;
    start.Record();

    for(size_t i = 0; i < timedRuns; ++i)
    {
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    stop.Record();
    stop.Synchronize();
    return stop.ElapsedSince(start) / static_cast<float>(timedRuns);
}

} // namespace binmatch
