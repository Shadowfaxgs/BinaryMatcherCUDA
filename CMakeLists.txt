cmake_minimum_required(VERSION 3.26 FATAL_ERROR)

set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.3/bin/nvcc)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

project(BinaryMatcherCUDA CXX CUDA)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CUDA_FLAGS "-lineinfo --ptxas-options=-v --use_fast_math")

find_package(OpenCV REQUIRED)

file(GLOB source
    "source/*.cu"
    "source/*.cpp"
)

add_executable(BinaryMatcherCUDA ${source})

set_property(TARGET BinaryMatcherCUDA
             PROPERTY CUDA_SEPARABLE_COMPILATION ON)


target_link_libraries(BinaryMatcherCUDA PRIVATE cudart curand ${OpenCV_LIBS})

# We need to add the path to the driver (libcuda.so) as an rpath,
#   so that the static cuda runtime can find it at runtime.
set_property(TARGET BinaryMatcherCUDA PROPERTY BUILD_RPATH ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})