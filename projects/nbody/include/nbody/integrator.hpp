
#include "particle.hpp"
#include "simulation_config.hpp"
#include <vector>
namespace nbody {

    //calculate and store acceleration for the current particle postions
void initialize_accelerations(std::vector<Particle> &particles,
                              const SimulationConfig &config);

// advance the particle system exactly by one step
void velocity_verlet_step(std::vector<Particle> &particles,
                          const SimulationConfig &config);
} // namespace nbody
