#pragma once

#include "particle.hpp"
#include "simulation_config.hpp"
#include "vec3.hpp"
#include <vector>
namespace nbody {
struct ConservationDiagnostics {
  // initializing these guys coz we might have to do some accumulations like +=
  // and we do not wanna do that on undefined variables
  double kinetic_energy{0.0};
  double potential_energy{0.0};
  double total_energy{0.0};

  Vec3 linear_momentum{};
  Vec3 angular_momentum{};
};

ConservationDiagnostics
compute_diagnostics(const std::vector<Particle> &particles,
                   const  SimulationConfig &config);

// we will reject a zero intial energy as that will divide by zero
double relative_energy_error(double current_energy, double initial_energy);
} // namespace nbody
