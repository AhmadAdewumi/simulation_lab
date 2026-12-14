#include "../include/nbody/integrator.hpp"

#include "../include/nbody/gravity.hpp"
#include "../include/nbody/validation.hpp"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nbody {
void initialize_accelerations(std::vector<Particle> &particles,
                              const SimulationConfig &config) {
  // compute and return vec containing acceleraition of every particle
  const std::vector<Vec3> accelerations =
      compute_accelerations(particles, config);

  // copy the calculated acceleration into corresponding particles
  for (std::size_t i{0}; i < particles.size(); ++i) {
    particles[i].acceleration = accelerations[i];
  }
}

// advance the particle system by ones step Sn -> Sn+1
void velocity_verlet_step(std::vector<Particle> &particles,
                          const SimulationConfig &config) {
  validate_config(config);
  for (const Particle &particle : particles) {
    validate_particle(particle);
  }

  // timestep values
  const double dt = config.time_step; // delta t
  const double half_dt_squared = 0.5 * dt * dt;

  // we make a temporary copy to work on, so the original system remains
  // unchanged if   an intermediate calculation fails, so, The original
  // particles remains untouched until the new state has been calculated
  // successfully, and also we are still gonna need the old values in the step 3
  // calculations
  std::vector<Particle> updated_particles = particles;

  // step 1: update positions using the old velocity and acc
  // implements the first vel verlet eqn
  for (std::size_t i{0}; i < particles.size(); ++i) {
    const Particle &current = particles[i];

    updated_particles[i].position = current.position + current.velocity * dt +
                                    current.acceleration * half_dt_squared;
  }

  // Ste[ 2] calc acceleration in new [positions]
  const std::vector<Vec3> new_accelerations =
      compute_accelerations(updated_particles, config);

  // step 3: update velocities using the average of the  old and new
  // accelerations
  for (std::size_t i{0}; i < particles.size(); ++i) {
    const Particle &current = particles[i];

    /*We use the average of the acceleration at the beginning and end of the
     * timestep to obtain the Velocity Verlet velocity update */
    const Vec3 new_velocity =
        current.velocity +
        (current.acceleration + new_accelerations[i]) * (0.5 * dt);

    // validate and store new state
    if (!new_velocity.is_finite()) {
      throw std::invalid_argument("Updated particle velocity is not finite");
    }

    updated_particles[i].velocity = new_velocity;
    updated_particles[i].acceleration = new_accelerations[i];
  }

  // exchange and save the new state
  particles.swap(updated_particles);
}
} // namespace nbody
