#pragma once

#include <cstddef>
#include <functional>

namespace binmatch
{

// Runs `run` `warmUpRuns` times untimed, then `timedRuns` times, synchronizing the device after each run.
// Returns the average time of a timed run in milliseconds, measured with CUDA events.
float AverageRunTimeMs(const std::function<void()>& run, size_t warmUpRuns, size_t timedRuns);

} // namespace binmatch
