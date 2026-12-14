
#include "../../include/nbody/cuda/gravity_cuda.hpp"
#include "../../include/nbody/gravity.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  using namespace nbody;

  SimulationConfig config;
  config.gravitational_constant = 1.0;
  config.softening_length = 0.01;

  std::vector<Particle> particles{{Vec3{0.0, 0.0, 0.0}, Vec3{}, Vec3{}, 1.0},
                                  {Vec3{1.0, 0.0, 0.0}, Vec3{}, Vec3{}, 2.0},
                                  {Vec3{0.0, 2.0, 0.0}, Vec3{}, Vec3{}, 3.0},
                                  {Vec3{-1.0, 0.0, 1.0}, Vec3{}, Vec3{}, 1.5},
                                  {Vec3{0.5, -1.0, 2.0}, Vec3{}, Vec3{}, 0.5}};

  // Calculate using the existing CPU implementation.
  const std::vector<Vec3> cpu = compute_accelerations(particles, config);

  // Calculate using the CUDA implementation.
  const std::vector<Vec3> gpu = compute_accelerations_cuda(particles, config);

  if (cpu.size() != gpu.size()) {
    std::cerr << "FAIL: Result sizes differ.\n";
    return 1;
  }

  double max_absolute_error = 0.0;
  double max_relative_error = 0.0;

  constexpr double absolute_tolerance = 1e-11;
  constexpr double relative_tolerance = 1e-10;

  for (std::size_t i = 0; i < cpu.size(); ++i) {
    const double cpu_values[] = {cpu[i].x, cpu[i].y, cpu[i].z};

    const double gpu_values[] = {gpu[i].x, gpu[i].y, gpu[i].z};

    for (int component = 0; component < 3; ++component) {
      const double reference = cpu_values[component];
      const double actual = gpu_values[component];

      if (!std::isfinite(actual)) {
        std::cerr << "FAIL: Non-finite GPU result.\n";
        return 1;
      }

      const double absolute_error = std::abs(actual - reference);

      const double relative_error =
          absolute_error / std::max(std::abs(reference), 1e-30);

      max_absolute_error = std::max(max_absolute_error, absolute_error);

      max_relative_error = std::max(max_relative_error, relative_error);

      const double tolerance =
          absolute_tolerance + relative_tolerance * std::abs(reference);

      if (absolute_error > tolerance) {
        std::cerr << "FAIL: CPU/GPU mismatch at particle " << i
                  << ", component " << component << '\n'
                  << "CPU: " << reference << '\n'
                  << "GPU: " << actual << '\n'
                  << "Absolute error: " << absolute_error << '\n';

        return 1;
      }
    }
  }

  std::cout << "CPU/GPU acceleration comparison PASSED\n";
  std::cout << "Particles: " << particles.size() << '\n';
  std::cout << "Maximum absolute error: " << max_absolute_error << '\n';
  std::cout << "Maximum relative error: " << max_relative_error << '\n';

  return 0;
}
