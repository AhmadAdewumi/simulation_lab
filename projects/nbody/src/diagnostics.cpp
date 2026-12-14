#include "../include/nbody/diagnostics.hpp"
#include "../include/nbody/validation.hpp"
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>

namespace nbody {
ConservationDiagnostics
compute_diagnostics(const std::vector<Particle> &particles,
                    const SimulationConfig &config) {
  validate_config(config);

  for (const Particle &particle : particles) {
    validate_particle(particle);
  }

  ConservationDiagnostics result{};

  const double G = config.gravitational_constant;

  const double epsilon_squared =
      config.softening_length * config.softening_length;

  // calc K.E and momentums, all share same loopcoz they require visiting every
  // element individually
  for (const Particle &particle : particles) {
    const double mass = particle.mass;
    result.kinetic_energy += 0.5 * mass * particle.velocity.squared_norm();
    result.linear_momentum += mass * particle.velocity;

    // momentum relative to the position of the object at the center
    result.angular_momentum +=
        particle.position.cross(particle.velocity) * mass;
  }

  // gravitational potential energy comes from interactions between pairs of
  // particles
  for (std::size_t i{0}; i < particles.size(); ++i) {
    // no particles intercats with itself, BA is same as Ab
    for (std::size_t j{i + 1}; j < particles.size(); ++j) {
      const Vec3 displacement = particles[j].position - particles[i].position;

      const double distance_squared =
          displacement.squared_norm() + epsilon_squared;

      const double softened_distance = std::sqrt(distance_squared);

      result.potential_energy -=
          G * particles[i].mass * particles[j].mass / softened_distance;
    }
  }

  result.total_energy = result.kinetic_energy + result.potential_energy;

  if (!std::isfinite(result.kinetic_energy) ||
      !std::isfinite(result.potential_energy) ||
      !std::isfinite(result.total_energy) ||
      !result.linear_momentum.is_finite() ||
      !result.angular_momentum.is_finite()) {
    throw std::overflow_error(
        "Conservation diagnostics produced a non-finite result");
  }

  return result;
}

double relative_energy_error(double current_energy, double initial_energy) {
  if (!std::isfinite(current_energy) || !std::isfinite(initial_energy)) {
    throw std::invalid_argument("Energy values must be finite");
  }

  if (initial_energy == 0.0) {
    throw std::domain_error(
        "Relative energy error is undefined for zero initial energy");
  }

  return std::abs(current_energy - initial_energy) / std::abs(initial_energy);
}
} // namespace nbody
