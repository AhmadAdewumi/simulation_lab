#pragma once
#include "particle.hpp"
#include "simulation_config.hpp"

namespace nbody {
    void validate_particle(const Particle& particle);
    void validate_config(const SimulationConfig& config);
}