
#include "../../include/nbody/cuda/cuda_check.cuh"
#include "../../include/nbody/cuda/device_buffer.cuh"
#include "../../include/nbody/cuda/gpu_simulation.hpp"
#include "../../include/nbody/cuda/gravity_kernels.cuh"
#include "../../include/nbody/gravity.hpp"
#include "../../include/nbody/simulation.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <driver_types.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int KERNEL_REPETITIONS = 100;
constexpr int KERNEL_BATCH_REPETITIONS = 5;
constexpr int KERNEL_WARMUP = 10;

struct CpuTiming {
  double construction_ms{};
  double run_ms{};

  double total_ms() const { return construction_ms + run_ms; }
};

struct GpuTiming {
  double construction_ms{};
  double run_ms{};
  double transfer_ms{};

  double total_ms() const { return construction_ms + run_ms + transfer_ms; }
};

struct KernelTiming {
  double naive_ms{};
  double tiled_ms{};
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

double median(std::vector<double> values) {
  if (values.empty()) {
    throw std::runtime_error("Cannot calculate median of empty data");
  }

  std::sort(values.begin(), values.end());

  const std::size_t middle = values.size() / 2;

  if (values.size() % 2 == 0) {
    return (values[middle - 1] + values[middle]) * 0.5;
  }

  return values[middle];
}

nbody::Particle make_particle(nbody::Vec3 position, nbody::Vec3 velocity,
                              double mass) {

  nbody::Particle particle{};
  particle.position = position;
  particle.velocity = velocity;
  particle.mass = mass;

  return particle;
}

// Deterministic initial conditions: every implementation receives
// exactly the same particle state for a given N.
std::vector<nbody::Particle> make_particles(std::size_t count) {
  std::mt19937_64 generator(42);

  std::uniform_real_distribution<double> position_distribution(-1.0, 1.0);
  std::uniform_real_distribution<double> velocity_distribution(-0.01, 0.01);
  std::uniform_real_distribution<double> mass_distribution(0.5, 1.5);

  std::vector<nbody::Particle> particles;
  particles.reserve(count);

  for (std::size_t i = 0; i < count; ++i) {
    const nbody::Vec3 position{position_distribution(generator),
                               position_distribution(generator),
                               position_distribution(generator)};

    const nbody::Vec3 velocity{velocity_distribution(generator),
                               velocity_distribution(generator),
                               velocity_distribution(generator)};

    particles.push_back(
        make_particle(position, velocity, mass_distribution(generator)));
  }

  return particles;
}

nbody::SimulationConfig make_config() {
  nbody::SimulationConfig config;
  config.gravitational_constant = 1.0;
  config.softening_length = 0.01;
  config.time_step = 0.0001;

  return config;
}

CpuTiming measure_cpu(const std::vector<nbody::Particle> &initial_particles,
                      const nbody::SimulationConfig &config,
                      std::size_t steps) {

  const auto construction_start = Clock::now();

  nbody::Simulation simulation(initial_particles, config);

  const auto construction_end = Clock::now();

  const auto run_start = Clock::now();

  simulation.run(steps);

  const auto run_end = Clock::now();

  return {elapsed_ms(construction_start, construction_end),
          elapsed_ms(run_start, run_end)};
}

GpuTiming measure_gpu(const std::vector<nbody::Particle> &initial_particles,
                      const nbody::SimulationConfig &config,
                      std::size_t steps) {

  const auto construction_start = Clock::now();

  nbody::GpuSimulation simulation(initial_particles, config);

  const auto construction_end = Clock::now();

  const auto run_start = Clock::now();

  simulation.run(steps);

  // GpuSimulation::run queues asynchronous kernel launches.
  // Synchronize before stopping the wall-clock timer.
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto run_end = Clock::now();

  const auto transfer_start = Clock::now();

  const auto final_particles = simulation.transfer_particles_to_cpu();

  const auto transfer_end = Clock::now();

  // Keep the returned state observably used.
  if (final_particles.size() != initial_particles.size()) {
    throw std::runtime_error(
        "GPU benchmark returned an incorrect particle count");
  }

  return {elapsed_ms(construction_start, construction_end),
          elapsed_ms(run_start, run_end),
          elapsed_ms(transfer_start, transfer_end)};
}

using GravityLauncherParam = void (*)(const double *, const double *,
                                      const double *, const double *, double *,
                                      double *, double *, std::size_t, double,
                                      double, cudaStream_t);

double measure_kernel(GravityLauncherParam launch, const double *x,
                      const double *y, const double *z, const double *mass,
                      double *ax, double *ay, double *az, std::size_t count,
                      double gravitational_constant, double epsilon_squared) {

  // Warm up the kernel before measuring it.
  for (int i = 0; i < KERNEL_WARMUP; ++i) {
    launch(x, y, z, mass, ax, ay, az, count, gravitational_constant,
           epsilon_squared, nullptr);
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start{};
  cudaEvent_t stop{};

  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  std::vector<double> batch_times;
  batch_times.reserve(KERNEL_BATCH_REPETITIONS);

  for (int batch = 0; batch < KERNEL_BATCH_REPETITIONS; ++batch) {

    CUDA_CHECK(cudaEventRecord(start, nullptr));

    for (int i = 0; i < KERNEL_REPETITIONS; ++i) {
      launch(x, y, z, mass, ax, ay, az, count, gravitational_constant,
             epsilon_squared, nullptr);
    }

    CUDA_CHECK(cudaEventRecord(stop, nullptr));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float batch_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&batch_ms, start, stop));

    // Store the average time per kernel launch for this batch.
    batch_times.push_back(static_cast<double>(batch_ms) / KERNEL_REPETITIONS);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  return median(batch_times);
}

KernelTiming
measure_gravity_kernels(const std::vector<nbody::Particle> &particles,
                        const nbody::SimulationConfig &config) {

  const std::size_t count = particles.size();

  if (count == 0) {
    return {};
  }

  std::vector<double> x(count);
  std::vector<double> y(count);
  std::vector<double> z(count);
  std::vector<double> mass(count);

  for (std::size_t i = 0; i < count; ++i) {
    x[i] = particles[i].position.x;
    y[i] = particles[i].position.y;
    z[i] = particles[i].position.z;
    mass[i] = particles[i].mass;
  }

  // Allocate all device memory before starting either kernel timer.
  nbody::cuda::DeviceBuffer<double> d_x(count);
  nbody::cuda::DeviceBuffer<double> d_y(count);
  nbody::cuda::DeviceBuffer<double> d_z(count);
  nbody::cuda::DeviceBuffer<double> d_mass(count);

  nbody::cuda::DeviceBuffer<double> d_ax(count);
  nbody::cuda::DeviceBuffer<double> d_ay(count);
  nbody::cuda::DeviceBuffer<double> d_az(count);

  const std::size_t bytes = count * sizeof(double);

  CUDA_CHECK(cudaMemcpy(d_x.get(), x.data(), bytes, cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaMemcpy(d_y.get(), y.data(), bytes, cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaMemcpy(d_z.get(), z.data(), bytes, cudaMemcpyHostToDevice));

  CUDA_CHECK(
      cudaMemcpy(d_mass.get(), mass.data(), bytes, cudaMemcpyHostToDevice));

  const double epsilon_squared =
      config.softening_length * config.softening_length;

  using GravityLauncher = void (*)(
      const double *, const double *, const double *, const double *, double *,
      double *, double *, std::size_t, double, double, cudaStream_t);

  const double naive_ms = measure_kernel(
      static_cast<GravityLauncher>(nbody::cuda::detail::launch_gravity_kernel),
      d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_ax.get(), d_ay.get(),
      d_az.get(), count, config.gravitational_constant, epsilon_squared);

  const double tiled_ms = measure_kernel(
      static_cast<GravityLauncher>(
          nbody::cuda::detail::launch_gravity_kernel_tiled),
      d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_ax.get(), d_ay.get(),
      d_az.get(), count, config.gravitational_constant, epsilon_squared);

  return {naive_ms, tiled_ms};
}

CpuTiming benchmark_cpu(const std::vector<nbody::Particle> &particles,
                        const nbody::SimulationConfig &config,
                        std::size_t steps, int repetitions) {

  std::vector<double> construction_times;
  std::vector<double> run_times;

  for (int i = 0; i < repetitions; ++i) {
    const CpuTiming timing = measure_cpu(particles, config, steps);

    construction_times.push_back(timing.construction_ms);
    run_times.push_back(timing.run_ms);
  }

  return {median(construction_times), median(run_times)};
}

GpuTiming benchmark_gpu(const std::vector<nbody::Particle> &particles,
                        const nbody::SimulationConfig &config,
                        std::size_t steps, int repetitions) {

  // One untimed execution warms up the CUDA runtime and kernels.
  {
    nbody::GpuSimulation warmup(particles, config);
    warmup.run(steps);
    CUDA_CHECK(cudaDeviceSynchronize());
    (void)warmup.transfer_particles_to_cpu();
  }

  std::vector<double> construction_times;
  std::vector<double> run_times;
  std::vector<double> transfer_times;

  for (int i = 0; i < repetitions; ++i) {
    const GpuTiming timing = measure_gpu(particles, config, steps);

    construction_times.push_back(timing.construction_ms);
    run_times.push_back(timing.run_ms);
    transfer_times.push_back(timing.transfer_ms);
  }

  return {median(construction_times), median(run_times),
          median(transfer_times)};
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::size_t steps = argc > 1 ? std::stoull(argv[1]) : 5;

    const int repetitions = argc > 2 ? std::stoi(argv[2]) : 5;

    const std::string csv_path = argc > 3 ? argv[3] : "nbody_benchmark.csv";

    if (steps == 0 || repetitions <= 0) {
      throw std::invalid_argument(
          "Steps and repetitions must both be positive");
    }

    int device = 0;
    cudaDeviceProp properties{};

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    std::cout << "GPU: " << properties.name << '\n';
    std::cout << "Steps per simulation: " << steps << '\n';
    std::cout << "Measurement repetitions: " << repetitions << '\n';
    std::cout << "Kernel warmup launches: " << KERNEL_WARMUP << '\n';
    std::cout << "Kernel launches per batch: " << KERNEL_REPETITIONS << '\n';
    std::cout << "Kernel measurement batches: " << KERNEL_BATCH_REPETITIONS
              << "\n\n";

    std::ofstream csv(csv_path);

    if (!csv) {
      throw std::runtime_error("Could not open CSV output file");
    }

    csv << "particles,steps,"
           "cpu_construction_ms,cpu_run_ms,cpu_total_ms,"
           "naive_kernel_ms,tiled_kernel_ms,"
           "gpu_construction_ms,gpu_run_ms,gpu_transfer_ms,"
           "gpu_total_ms,"
           "speedup_excluding_final_transfer,"
           "end_to_end_speedup\n";

    std::cout << std::fixed << std::setprecision(4);

    std::cout << std::setw(10) << "N" << std::setw(14) << "CPU total"
              << std::setw(14) << "Naive kernel" << std::setw(14)
              << "Tiled kernel" << std::setw(14) << "GPU run" << std::setw(14)
              << "GPU total" << std::setw(16) << "No final D2H" << std::setw(12)
              << "End-to-end" << '\n';

    const std::vector<std::size_t> particle_counts{128,  256,  512,
                                                   1024, 2048, 4096};

    const nbody::SimulationConfig config = make_config();

    for (const std::size_t count : particle_counts) {
      const auto particles = make_particles(count);

      const CpuTiming cpu =
          benchmark_cpu(particles, config, steps, repetitions);

      const KernelTiming kernels = measure_gravity_kernels(particles, config);

      const GpuTiming gpu =
          benchmark_gpu(particles, config, steps, repetitions);

      const double gpu_time_without_final_transfer =
          gpu.construction_ms + gpu.run_ms;

      const double speedup_excluding_final_transfer =
          cpu.total_ms() / gpu_time_without_final_transfer;

      const double end_to_end_speedup = cpu.total_ms() / gpu.total_ms();

      std::cout << std::setw(10) << count << std::setw(14) << cpu.total_ms()
                << std::setw(14) << kernels.naive_ms << std::setw(14)
                << kernels.tiled_ms << std::setw(14) << gpu.run_ms
                << std::setw(14) << gpu.total_ms() << std::setw(16)
                << speedup_excluding_final_transfer << std::setw(12)
                << end_to_end_speedup << '\n';

      csv << count << ',' << steps << ',' << cpu.construction_ms << ','
          << cpu.run_ms << ',' << cpu.total_ms() << ',' << kernels.naive_ms
          << ',' << kernels.tiled_ms << ',' << gpu.construction_ms << ','
          << gpu.run_ms << ',' << gpu.transfer_ms << ',' << gpu.total_ms()
          << ',' << speedup_excluding_final_transfer << ','
          << end_to_end_speedup << '\n';
    }

    std::cout << "\nResults written to: " << csv_path << '\n';
  } catch (const std::exception &error) {
    std::cerr << "Benchmark failed: " << error.what() << '\n';
    return 1;
  }

  return 0;
}
