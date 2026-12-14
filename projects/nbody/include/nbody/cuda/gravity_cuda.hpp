

#include "../particle.hpp"
#include "../simulation_config.hpp"
#include <vector>

namespace nbody{

    std::vector<Vec3> compute_accelerations_cuda(
        const std::vector<Particle>& particles, const SimulationConfig& config
    );
}