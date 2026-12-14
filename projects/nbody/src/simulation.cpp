
#include "../include/nbody/validation.hpp"
#include <cmath>
#include <stdexcept>

namespace nbody {

void validate_particle(const Particle &particle) {
  if (!std::isfinite(particle.mass) || particle.mass <= 0.0) {
    throw std::invalid_argument("Particle mass must be finite and positive");
  }

  if (!particle.position.is_finite()) {
    throw std::invalid_argument("particle position must contain finite values");
  }

  if (!particle.velocity.is_finite()) {
    throw std::invalid_argument("paricle velocity must contain finite values");
  }

  if (!particle.acceleration.is_finite()) {
    throw std::invalid_argument(
        "paricle acceleration must contain finite values");
  }
}

void validate_config(const SimulationConfig &config) {
  if (!std::isfinite(config.gravitational_constant) ||
      config.gravitational_constant < 0.0) {
    throw std::invalid_argument(
        "Gravitational constant must be finite and non-negative");
  }

  // our initial model require positive softening
  if (!std::isfinite(config.softening_length) ||
      config.softening_length <= 0.0) {
    throw std::invalid_argument("Softening length must be finite and positive");
  }

  if (!std::isfinite(config.time_step) || config.time_step <= 0.0) {
    throw std::invalid_argument("Time step must be finite and positive");
  }
}
} // namespace nbody
