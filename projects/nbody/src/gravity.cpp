
#include "../include/nbody/gravity.hpp"
#include "../include/nbody/validation.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace nbody {
std::vector<Vec3> compute_accelerations(const std::vector<Particle> &particles,
                                        const SimulationConfig &config) {
  validate_config(config);

  for (const Particle &particle : particles) {
    validate_particle(particle);
  }

  const std::size_t particle_count = particles.size();
  std::vector<Vec3> accelerations(particle_count, Vec3{});

  const double G = config.gravitational_constant;
  const double epsilon_squared =
      config.softening_length * config.softening_length;

  for (std::size_t i{0}; i < particle_count; ++i) {
    Vec3 acceleration{};

    const Vec3 position_i = particles[i].position;

    // calculate the acceleration of all the other objects excluding the target
    for (std::size_t j{0}; j < particle_count; ++j) {
      if (i == j) {
        continue;
      }

      const Vec3 displacement = particles[j].position - position_i;

      const double distance_squared =
          displacement.squared_norm() + epsilon_squared;

      const double inverse_distance_cubed =
          1.0 / (distance_squared * std::sqrt(distance_squared));

      const double scale = G * particles[j].mass * inverse_distance_cubed;
      acceleration += displacement * scale;
    }

    if (!acceleration.is_finite()) {
      throw std::overflow_error("Gravitational acceleration is not finite");
    }

    accelerations[i] = acceleration;
  }

  return accelerations;
}
} // namespace nbody
