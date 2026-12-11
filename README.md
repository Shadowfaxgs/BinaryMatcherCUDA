# BinaryMatcherCUDA
Binary descriptor matcher implemented using CUDA

This projects implements a simple binary descriptor matching (Hamming Distance) using CUDA.
Currently, implementation only supports Brute-Force Matching (Nearest Neighbour), but k-Nearest Neighbour matching could
be implemented easily.  

I have implemented five CUDA kernels. One naive kernel as the base implementation, one where I make use of
the shared memory, one where I read in descriptors by 64-bit values, one where the global reads are optimized,
and one that uses tensor cores.

The first four kernels compute the Hamming distance with popcount instructions, and profiling shows they are
limited by popcount throughput. The tensor core kernel instead uses
`hamming(q, t) = popc(q) + popc(t) - 2 * popc(q & t)`: the 1-bit tensor core instruction
`mma.sync.m16n8k256 ... .and.popc` computes `popc(q & t)` for 16 queries x 8 train descriptors at once.
Each warp keeps two tiles of 16 queries in registers, and each block of 8 warps (256 queries) streams the train
descriptors through shared memory in tiles of 128, double buffered with `cp.async`, computing `popc(t)` once per
tile.
It needs a GPU with compute capability 8.0 (Ampere) or newer.

Results are compared with OpenCV CPU version and execution times are compared with OpenCV CUDA version.

## Layout

| Path | Contents |
|---|---|
| `source/BinaryMatcher.h` | Public API: `LaunchMatcher`, the `MatcherKernel` enum and descriptor constants |
| `source/BinaryMatcherKernels.cu` | The five CUDA kernels and `LaunchMatcher` |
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
exact copies of train descriptors, on ties (which go to the lowest train index), and at the minimum and
maximum distances (0 and 512). They also check that descriptor counts that are not multiples of 32, and
descriptor buffers the tensor core kernel cannot load (not 16-byte aligned), are rejected.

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

| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | Tensor core (ms) | OpenCV GPU (ms) | Mismatches naive / shared / 64 / 64 opt. / tensor |
|---|---|---|---|---|---|---|---|
| 32000 | 42.71 | 18.27 | 17.10 | 16.88 | 1.59 | 102.06 | 0 / 0 / 0 / 0 / 0 |
| 64000 | 169.86 | 71.02 | 66.89 | 66.75 | 5.74 | 409.29 | 0 / 0 / 0 / 0 / 0 |
| 96000 | 320.62 | 152.20 | 142.63 | 139.56 | 12.37 | 919.41 | 0 / 0 / 0 / 0 / 0 |
| 128000 | 599.38 | 269.59 | 256.09 | 250.75 | 22.82 | 1632.03 | 0 / 0 / 0 / 0 / 0 |
| 160000 | 961.30 | 411.60 | 397.53 | 382.15 | 34.82 | 2551.54 | 0 / 0 / 0 / 0 / 0 |
