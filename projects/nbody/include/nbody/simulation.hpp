
#include "particle.hpp"
#include "simulation_config.hpp"
#include <cstddef>
#include <vector>

namespace nbody {
class Simulation {
public:
  Simulation(std::vector<Particle> particles, SimulationConfig config);

  // advanvance the system by one step
  void step();
  // advance the system by a number of time steps
  void run(std::size_t number_of_steps);

  // read only access to the current particle state
  const std::vector<Particle> &particles() const;

  const SimulationConfig &config() const;

  std::size_t step_count() const;

  double elapsed_time() const;

private:
  std::vector<Particle> particles_;
  SimulationConfig config_;
  // to know the simualtion progress
  std::size_t step_count_{0}; // measures the number of iterations
  double elapsed_time_{
      0.0}; // measures the physical time represented by those iterations
};

} // namespace nbody
