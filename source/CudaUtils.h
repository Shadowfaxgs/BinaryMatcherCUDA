#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace binmatch
{

inline void CheckCuda(cudaError_t result, const char* expression, const char* file, int line)
{
    if(result != cudaSuccess)
    {
        throw std::runtime_error(std::string(expression) + " failed at " + file + ":" + std::to_string(line) +
                                 ": " + cudaGetErrorString(result));
    }
}

#define CUDA_CHECK(expression) ::binmatch::CheckCuda((expression), #expression, __FILE__, __LINE__)

// Owns a device allocation of `size` elements of T.
template <typename T>
class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t size) : size_(size)
    {
        CUDA_CHECK(cudaMalloc(&data_, size_ * sizeof(T)));
    }

    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size())
    {
        CopyFrom(host);
    }

    ~DeviceBuffer()
    {
        cudaFree(data_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
    {
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        return *this;
    }

    T* Data() { return data_; }
    const T* Data() const { return data_; }
    size_t Size() const { return size_; }

    void CopyFrom(const std::vector<T>& host)
    {
        if(host.size() != size_)
        {
            throw std::invalid_argument("DeviceBuffer::CopyFrom: size mismatch");
        }
        CUDA_CHECK(cudaMemcpy(data_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> ToHost() const
    {
        std::vector<T> host(size_);
        CUDA_CHECK(cudaMemcpy(host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    void Clear()
    {
        CUDA_CHECK(cudaMemset(data_, 0, size_ * sizeof(T)));
    }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

// Owns a CUDA event.
class CudaEvent
{
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { cudaEventDestroy(event_); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void Record() { CUDA_CHECK(cudaEventRecord(event_)); }
    void Synchronize() { CUDA_CHECK(cudaEventSynchronize(event_)); }

    // Milliseconds from `start` to this event. Both must have been recorded and completed.
    float ElapsedSince(const CudaEvent& start) const
    {
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.event_, event_));
        return milliseconds;
    }

private:
    cudaEvent_t event_ = nullptr;
};

} // namespace binmatch
