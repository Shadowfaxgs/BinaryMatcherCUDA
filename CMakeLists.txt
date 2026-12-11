cmake_minimum_required(VERSION 3.26 FATAL_ERROR)

set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.3/bin/nvcc)
set(CMAKE_CUDA_ARCHITECTURES native)

project(BinaryMatcherCUDA CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --use_fast_math")

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

# Matcher kernels and host helpers, shared by the benchmark and the tests.
add_library(BinaryMatcher STATIC
    source/BinaryMatcherKernels.cu
    source/Benchmark.cpp
    source/CpuMatcher.cpp
    source/Descriptors.cpp
)
target_include_directories(BinaryMatcher PUBLIC source)
target_link_libraries(BinaryMatcher PUBLIC CUDA::cudart)
target_compile_options(BinaryMatcher PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>
)

# Benchmark executable: prints one Markdown table row (see scripts/benchmark.sh).
add_executable(BinaryMatcherCUDA source/main.cpp)
target_link_libraries(BinaryMatcherCUDA PRIVATE BinaryMatcher ${OpenCV_LIBS})
target_compile_options(BinaryMatcherCUDA PRIVATE -Wall -Wextra)

# Tests (GoogleTest). Run with: ctest --test-dir build
include(CTest)
if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    add_executable(BinaryMatcherTests tests/BinaryMatcherTests.cpp)
    target_link_libraries(BinaryMatcherTests PRIVATE BinaryMatcher GTest::gtest_main)
    target_compile_options(BinaryMatcherTests PRIVATE -Wall -Wextra)
    include(GoogleTest)
    gtest_discover_tests(BinaryMatcherTests)
endif()
