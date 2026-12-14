
#pragma once
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <stdexcept>
#include <string>
namespace nbody::cuda {

inline void check(cudaError_t error, const char *expression, const char *file,
                  int line) {
  if (error != cudaSuccess) {
    throw std::runtime_error(
        std::string("CUDA error: ") + cudaGetErrorString(error) +
        " | Expression: " + expression + " | File: " + file +
        " | Line: " + std::to_string(line));
  }
}

} // namespace nbody::cuda

#define CUDA_CHECK(expression)                                                 \
  ::nbody::cuda::check((expression), #expression, __FILE__, __LINE__)
