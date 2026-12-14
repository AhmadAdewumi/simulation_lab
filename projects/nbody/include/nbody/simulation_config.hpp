#pragma once

namespace nbody {
struct SimulationConfig {
  double gravitational_constant{1.0};
  double softening_length{1e-3};
  double time_step{1e-3};
};
} // namespace nbody
