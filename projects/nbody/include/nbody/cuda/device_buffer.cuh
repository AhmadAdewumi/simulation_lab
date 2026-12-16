#pragma once

#include "cuda_check.cuh"

#include <cstddef>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <utility>
namespace nbody::cuda {

template <typename T> class DeviceBuffer {
public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) {
    if (count == 0) {
      return;
    }

    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("Device buffer size overflow");
    }
    
    CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void **>(&data_), count * sizeof(T)));
    count_ = count;

  }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  DeviceBuffer(DeviceBuffer &&other)
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer &&other) {
    if (this != &other) {
      if (data_ != nullptr) {
        cudaFree(data_);
      }

      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }

    return *this;
  }

  T *get() { return data_; }

  const T *get() const { return data_; }

  std::size_t size() const noexcept { return count_; }

private:
  T *data_{nullptr};
  std::size_t count_{0};
};

} // namespace nbody::cuda
