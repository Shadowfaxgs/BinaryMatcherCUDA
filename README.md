# BinaryMatcherCUDA
Binary descriptor matcher implemented using CUDA

This projects implements a simple binary descriptor matching (Hamming Distance) using CUDA.
Currently, implementation only supports Brute-Force Matching (Nearest Neighbour), but k-Nearest Neighbour matching could
be implemented easily.  

I have implemented four CUDA kernels. One naive kernel as the base implementation, one where I make use of
the shared memory, one where I read in descriptors by 64-bit values and one where the global reads are optimized.

Results are compared with OpenCV CPU version and execution times are compared with OpenCV CUDA version.

## Layout

| Path | Contents |
|---|---|
| `source/BinaryMatcher.h` | Public API: `LaunchMatcher`, the `MatcherKernel` enum and descriptor constants |
| `source/BinaryMatcherKernels.cu` | The four CUDA kernels and `LaunchMatcher` |
| `source/CudaUtils.h` | `CUDA_CHECK`, RAII `DeviceBuffer<T>` and `CudaEvent` |
| `source/CpuMatcher.{h,cpp}` | Brute-force CPU reference matcher used by the tests |
| `source/Descriptors.{h,cpp}` | Reproducible random descriptor generation |
| `source/Benchmark.{h,cpp}` | Warm-up and CUDA-event timing |
| `source/main.cpp` | Benchmark executable, compares against OpenCV |
| `tests/BinaryMatcherTests.cpp` | GoogleTest suite |
| `scripts/benchmark.sh` | Runs the benchmark for several N |

## Build and test

Requires the CUDA toolkit, OpenCV with CUDA modules and GoogleTest.

```
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

The tests check every kernel against the CPU reference matcher on random descriptors, on queries planted as
exact copies of train descriptors, and on ties (which go to the lowest train index). They also check that
descriptor counts that are not multiples of 32 are rejected.

## Usage

```
./BinaryMatcherCUDA [--seed S] [N] # match N query against N train descriptors (default 160000)
./BinaryMatcherCUDA --header       # print the table header
```

N must be a positive multiple of 32. Each run prints one Markdown table row with the time of every kernel and
the number of queries whose match differs from OpenCV's CPU matcher. The descriptors are random and differ on
every run; the seed is printed to stderr, and `--seed S` repeats a run with the same descriptors.

To benchmark several sizes (`--seed S` uses the same seed for every run):

```
scripts/benchmark.sh [--seed S] build/BinaryMatcherCUDA [N ...]   # default N: 32000 64000 96000 128000 160000
```

## Benchmark

Here are the current benchmark results on Nvidia 3060Ti, matching N query against N train descriptors.
Each time is the average of 10 runs after 10 warm-up runs, measured with CUDA events. The OpenCV time is
for `matchAsync` only, without downloading the matches or converting them with `matchConvert`.
To reproduce the descriptors, run `scripts/benchmark.sh --seed 42 build/BinaryMatcherCUDA`.

| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | OpenCV GPU (ms) | Mismatches naive / shared / 64 / 64 opt. |
|---|---|---|---|---|---|---|
| 32000 | 42.88 | 18.36 | 17.13 | 16.81 | 101.30 | 0 / 0 / 0 / 0 |
| 64000 | 169.62 | 70.14 | 66.72 | 65.34 | 407.47 | 0 / 0 / 0 / 0 |
| 96000 | 320.62 | 151.68 | 142.99 | 141.13 | 932.25 | 0 / 0 / 0 / 0 |
| 128000 | 605.30 | 273.44 | 259.79 | 249.50 | 1630.08 | 0 / 0 / 0 / 0 |
| 160000 | 976.21 | 423.09 | 392.31 | 394.33 | 2565.47 | 0 / 0 / 0 / 0 |
