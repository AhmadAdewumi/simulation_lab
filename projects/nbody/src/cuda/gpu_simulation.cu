

#include "../../include/nbody/cuda/gpu_simulation.hpp"

#include "../../include/nbody/cuda/cuda_check.cuh"
#include "../../include/nbody/cuda/device_buffer.cuh"
#include "../../include/nbody/cuda/gravity_kernels.cuh"

#include "../../include/nbody/validation.hpp"

#include <cmath>
#include <cstddef>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nbody {
namespace {
constexpr unsigned int THREADS_PER_BLOCK = 256;

// kernel to update particle positions
__global__ void position_update_kernel(double *x, double *y, double *z,
                                       const double *vx, const double *vy,
                                       const double *vz, const double *ax,
                                       const double *ay, const double *az,
                                       std::size_t particle_count, double dt,
                                       double half_dt_squared) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= particle_count) {
    return;
  }

  x[i] += vx[i] * dt + ax[i] * half_dt_squared;
  y[i] += vy[i] * dt + ay[i] * half_dt_squared;
  z[i] += vz[i] * dt + az[i] * half_dt_squared;
}

// for the gravity kernel, we can reuse the launch gravity kerenl we have before

// update particle velocities
__global__ void velocity_update_kernel(
    double *vx, double *vy, double *vz, const double *ax, const double *ay,
    const double *az, const double *next_ax, const double *next_ay,
    const double *next_az, std::size_t particle_count, double half_dt) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= particle_count) {
    return;
  }
  vx[i] += (ax[i] + next_ax[i]) * half_dt;
  vy[i] += (ay[i] + next_ay[i]) * half_dt;
  vz[i] += (az[i] + next_az[i]) * half_dt;
}

unsigned int calculate_blocks(std::size_t n) {
  const unsigned int blocks =
      n / THREADS_PER_BLOCK + (n % THREADS_PER_BLOCK != 0);

  if (blocks > std::numeric_limits<unsigned int>::max()) {
    throw std::overflow_error(
        "grid size overflow for calculate blocks in gpu_simulation");
  }

  return blocks;
}
} // namespace

struct GpuSimulation::Impl {
  std::size_t particle_count; // no of particles count
  SimulationConfig simulation_config;

  // Particle position.
  cuda::DeviceBuffer<double> d_x;
  cuda::DeviceBuffer<double> d_y;
  cuda::DeviceBuffer<double> d_z;

  // Particle velocity.
  cuda::DeviceBuffer<double> d_vx;
  cuda::DeviceBuffer<double> d_vy;
  cuda::DeviceBuffer<double> d_vz;

  // Current acceleration.
  cuda::DeviceBuffer<double> d_ax;
  cuda::DeviceBuffer<double> d_ay;
  cuda::DeviceBuffer<double> d_az;

  // Next acceleration.
  cuda::DeviceBuffer<double> d_next_ax;
  cuda::DeviceBuffer<double> d_next_ay;
  cuda::DeviceBuffer<double> d_next_az;

  // Particle mass.
  cuda::DeviceBuffer<double> d_mass;

  std::size_t current_step_count{0};
  double current_elapsed_time{0.0};

  Impl(const std::vector<Particle> &particles, SimulationConfig &config)
      : particle_count(particles.size()), simulation_config(config),
        d_x(particle_count), d_y(particle_count), d_z(particle_count),
        d_vx(particle_count), d_vy(particle_count), d_vz(particle_count),
        d_ax(particle_count), d_ay(particle_count), d_az(particle_count),
        d_next_ax(particle_count), d_next_ay(particle_count),
        d_next_az(particle_count), d_mass(particle_count) {

    // empty simulation
    if (particle_count == 0) {
      return;
    }

    std::vector<double> x(particle_count);
    std::vector<double> y(particle_count);
    std::vector<double> z(particle_count);

    std::vector<double> vx(particle_count);
    std::vector<double> vy(particle_count);
    std::vector<double> vz(particle_count);

    std::vector<double> mass(particle_count);

    // convert from AoS to SoA
    for (std::size_t i = 0; i < particle_count; ++i) {

      x[i] = particles[i].position.x;
      y[i] = particles[i].position.y;
      z[i] = particles[i].position.z;

      vx[i] = particles[i].velocity.x;
      vy[i] = particles[i].velocity.y;
      vz[i] = particles[i].velocity.z;

      mass[i] = particles[i].mass;
    }

    const std::size_t bytes = particle_count * sizeof(double);

    // Initial host-to-device transfer.
    CUDA_CHECK(cudaMemcpy(d_x.get(), x.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_y.get(), y.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_z.get(), z.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(
        cudaMemcpy(d_vx.get(), vx.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(
        cudaMemcpy(d_vy.get(), vy.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(
        cudaMemcpy(d_vz.get(), vz.data(), bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(
        cudaMemcpy(d_mass.get(), mass.data(), bytes, cudaMemcpyHostToDevice));

    // calculate initial acceleration
    const double epsilon_squared =
        config.softening_length * config.softening_length;

    cuda::detail::launch_gravity_kernel_tiled(
        d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_ax.get(), d_ay.get(),
        d_az.get(), particle_count, config.gravitational_constant,
        epsilon_squared, nullptr);

    // Ensure initial acceleration is ready before construction completes
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  void step() {
    if (current_step_count == std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("GPU simulation step counter overflow");
    }

    const double dt = simulation_config.time_step;

    const double next_elapsed_time = current_elapsed_time + dt;

    if (!std::isfinite(next_elapsed_time)) {
      throw std::overflow_error(
          "simulation elapsed time overflow in gpu_simualtion");
    }

    // in case of empty simulation
    if (particle_count == 0) {
      ++current_step_count;
      current_elapsed_time = next_elapsed_time;
      return;
    }

    const unsigned int blocks = calculate_blocks(particle_count);

    const double half_dt_squared = 0.5 * dt * dt;
    const double half_dt = 0.5 * dt;

    // Update positions.
    position_update_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_x.get(), d_y.get(), d_z.get(), d_vx.get(), d_vy.get(), d_vz.get(),
        d_ax.get(), d_ay.get(), d_az.get(), particle_count, dt,
        half_dt_squared);

    CUDA_CHECK(cudaGetLastError());

    // calc new acceleration
    cuda::detail::launch_gravity_kernel_tiled(
        d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_next_ax.get(),
        d_next_ay.get(), d_next_az.get(), particle_count,
        simulation_config.gravitational_constant,
        simulation_config.softening_length * simulation_config.softening_length,
        nullptr);

    // Update velocities using old and new acceleration.
    velocity_update_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_vx.get(), d_vy.get(), d_vz.get(), d_ax.get(), d_ay.get(), d_az.get(),
        d_next_ax.get(), d_next_ay.get(), d_next_az.get(), particle_count,
        half_dt);

    CUDA_CHECK(cudaGetLastError());

    // The new acceleration becomes the current acceleration
    // Swap ownership; no device-to-device copy is necessary
    std::swap(d_ax, d_next_ax);
    std::swap(d_ay, d_next_ay);
    std::swap(d_az, d_next_az);

    ++current_step_count;
    current_elapsed_time = next_elapsed_time;
  }
};

GpuSimulation::GpuSimulation(std::vector<Particle> particles,
                             SimulationConfig config) {
  validate_config(config);
  for (const Particle &particle : particles) {
    validate_particle(particle);
  }

  impl_ = std::make_unique<Impl>(particles, config);
}

GpuSimulation::~GpuSimulation() = default;

GpuSimulation::GpuSimulation(GpuSimulation &&) noexcept = default;

GpuSimulation &GpuSimulation::operator=(GpuSimulation &&) noexcept = default;

void GpuSimulation::step() { return impl_->step(); }

void GpuSimulation::run(std::size_t number_of_steps) {
  for (std::size_t i{0}; i < number_of_steps; ++i) {
    step();
  }
}

std::vector<Particle> GpuSimulation::transfer_particles_to_cpu() const {
  const std::size_t n = impl_->particle_count;

  if (n == 0) {
    return {};
  }

  const std::size_t no_of_bytes = n * sizeof(double);

  std::vector<double> x(n), y(n), z(n);
  std::vector<double> vx(n), vy(n), vz(n);
  std::vector<double> ax(n), ay(n), az(n);
  std::vector<double> mass(n);

  CUDA_CHECK(cudaMemcpy(x.data(), impl_->d_x.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(y.data(), impl_->d_y.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(z.data(), impl_->d_z.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(vx.data(), impl_->d_vx.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(vy.data(), impl_->d_vy.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(vz.data(), impl_->d_vz.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(ax.data(), impl_->d_ax.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(ay.data(), impl_->d_ay.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(az.data(), impl_->d_az.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(mass.data(), impl_->d_mass.get(), no_of_bytes,
                        cudaMemcpyDeviceToHost));

  std::vector<Particle> particles(n);

  for (std::size_t i{0}; i < n; ++i) {
    particles[i].position = Vec3{x[i], y[i], z[i]};
    particles[i].velocity = Vec3{vx[i], vy[i], vz[i]};
    particles[i].acceleration = Vec3{ax[i], ay[i], az[i]};

    particles[i].mass = mass[i];
    validate_particle(particles[i]);
  }
  return particles;
}

const SimulationConfig &GpuSimulation::config() const {
  return impl_->simulation_config;
}

std::size_t GpuSimulation::particle_count() const {
  return impl_->particle_count;
}

std::size_t GpuSimulation::step_count() const {
  return impl_->current_step_count;
}

double GpuSimulation::elapsed_time() const {
  return impl_->current_elapsed_time;
}

} // namespace nbody
