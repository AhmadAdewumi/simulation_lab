
#include "../particle.hpp"
#include "../simulation_config.hpp"

#include <cstddef>
#include <memory>
#include <vector>
namespace nbody {
class GpuSimulation {

public:
  GpuSimulation(std::vector<Particle> particle, SimulationConfig config);
  ~GpuSimulation();

  // to avoid double free problem
  GpuSimulation(const GpuSimulation&) = delete;
  GpuSimulation& operator=(const GpuSimulation&) = delete;

  GpuSimulation(GpuSimulation&&) noexcept;
  GpuSimulation& operator=(GpuSimulation&&) noexcept;

  // advance simualtion exactly by one step
  void step();
  void run(std::size_t number_of_steps);

  // transfer current gpu particle state to the cpu memory
  std::vector<Particle> transfer_particles_to_cpu() const;

  // simulation metadata
  const SimulationConfig &config() const;
  std::size_t particle_count() const;
  std::size_t step_count() const;
  double elapsed_time() const;

private:
  // forward declaration here
  // Pimpl --> pointer to implementation
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace nbody
