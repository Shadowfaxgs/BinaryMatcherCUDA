# BinaryMatcherCUDA
Binary descriptor matcher implemented using CUDA

This projects implements a simple binary descriptor matching (Hamming Distance) using CUDA.
Currently, implementation only supports Brute-Force Matching (Nearest Neighbour), but k-Nearest Neighbour matching could
be implemented easily.  

I have implemented four CUDA kernels. One naive kernel as the base implementation, one where I make use of
the shared memory, one where I read in descriptors by 64-bit values and one where the global reads are optimized.

Results are compared with OpenCV CPU version and execution times are compared with OpenCV CUDA version.

## Usage

```
./BinaryMatcherCUDA [N]      # match N query against N train descriptors (default 160000)
./BinaryMatcherCUDA --header # print the table header
```

N must be a positive multiple of 32. Each run prints one Markdown table row with the time of every kernel and
the number of queries whose match differs from OpenCV's CPU matcher. To benchmark several sizes:

```
scripts/benchmark.sh build/BinaryMatcherCUDA [N ...]   # default N: 32000 64000 96000 128000 160000
```

## Benchmark

Here are the current benchmark results on Nvidia 3060Ti, matching N query against N train descriptors.
Each time is the average of 10 runs after 10 warm-up runs, measured with CUDA events. The OpenCV time is
for `matchAsync` only, without downloading the matches or converting them with `matchConvert`.

| N | Naive (ms) | Shared (ms) | Shared 64-bit (ms) | Shared 64-bit opt. (ms) | OpenCV GPU (ms) | Mismatches naive / shared / 64 / 64 opt. |
|---|---|---|---|---|---|---|
| 32000 | 43.31 | 26.02 | 20.48 | 16.66 | 101.54 | 0 / 0 / 0 / 0 |
| 64000 | 169.11 | 92.62 | 71.69 | 64.96 | 408.58 | 0 / 0 / 0 / 0 |
| 96000 | 320.49 | 200.62 | 154.07 | 138.74 | 955.02 | 0 / 0 / 0 / 0 |
| 128000 | 598.59 | 359.31 | 278.46 | 248.68 | 1659.30 | 0 / 0 / 0 / 0 |
| 160000 | 975.70 | 560.91 | 445.65 | 384.26 | 2566.10 | 0 / 0 / 0 / 0 |
