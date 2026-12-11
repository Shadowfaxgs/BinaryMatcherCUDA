# BinaryMatcherCUDA
Binary descriptor matcher implemented using CUDA

This projects implements a simple binary descriptor matching (Hamming Distance) using CUDA.
Currently, implementation only supports Brute-Force Matching (Nearest Neighbour), but k-Nearest Neighbour matching could
be implemented easily.  

I have implemented four CUDA kernels. One naive kernel as the base implementation, one where I make use of
the shared memory, one where I read in descriptors by 64-bit values and one where the global reads are optimized.

Results are compared with OpenCV CPU version and execution times are compared with OpenCV CUDA version.

Here are the current benchmark results on Nvidia 3060Ti, with 160.000 query and train descriptors.
Each time is the average of 10 runs after 10 warm-up runs, measured with CUDA events. The OpenCV time is
for `matchAsync` only, without downloading the matches or converting them with `matchConvert`.

Time to run naive kernel : 959.1811523 ms

Time to run shared memory kernel : 547.6361084 ms

Time to run shared memory 64 Bit kernel : 425.5667114 ms

Time to run shared memory 64 Bit Optimized kernel : 374.9699402 ms

Time to run OpenCV GPU matcher (matchAsync) : 2536.855469 ms
