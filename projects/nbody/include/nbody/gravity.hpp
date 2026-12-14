

#include "particle.hpp"
#include "simulation_config.hpp"
#include "vec3.hpp"
#include <vector>
namespace nbody {
std::vector<Vec3> compute_accelerations(const std::vector<Particle> &particles,
                                        const SimulationConfig &config);
}
