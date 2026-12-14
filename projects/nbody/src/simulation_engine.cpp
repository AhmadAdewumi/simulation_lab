
#include "../include/nbody/simulation.hpp"

#include "../include/nbody/integrator.hpp"
#include "../include/nbody/validation.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nbody {
Simulation::Simulation(std::vector<Particle> particles, SimulationConfig config)
    : particles_(std::move(particles)), config_(config) {
  validate_config(config);

  // establish the
  initialize_accelerations(particles_, config_);
}

void Simulation::step() {
  if (step_count_ == std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("Simulation step counter overflow");
  }

  const double next_elapsed_time = elapsed_time_ + config_.time_step;

  if (!std::isfinite(next_elapsed_time)) {
    throw std::overflow_error("Simulation elapsed time overflow");
  }

  // updates the particle state
  velocity_verlet_step(particles_, config_);

  ++step_count_;
  elapsed_time_ = next_elapsed_time;
}

void Simulation::run(std::size_t number_of_steps) {
  for (std::size_t i{0}; i < number_of_steps; ++i) {
    step();
  }
}

const std::vector<Particle> &Simulation::particles() const {
  return particles_;
}

const SimulationConfig &Simulation::config() const { return config_; }

std::size_t Simulation::step_count() const { return step_count_; }

double Simulation::elapsed_time() const { return elapsed_time_; }
} // namespace nbody
