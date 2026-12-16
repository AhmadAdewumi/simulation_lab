
#include "../../include/nbody/gravity.hpp"
#include "../../include/nbody/validation.hpp"

#include "../../include/nbody/cuda/cuda_check.cuh"
#include "../../include/nbody/cuda/device_buffer.cuh"
#include "../../include/nbody/cuda/gravity_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <vector>

constexpr int GRAVITY_TILE_SIZE = 256;

namespace nbody {

// // forward declaration for the tiled kernel
// template <int BLOCK_SIZE>
// __global__ void
// gravity_tiled_kernel(const double *x, const double *y, const double *z,
//                      const double *mass, double *ax, double *ay, double *az,
//                      std::size_t particle_count, double
//                      gravitational_constant, double epsilon_squared);

namespace {
constexpr unsigned int THREADS_PER_BLOCK = 256;

__global__ void gravity_kernel(const double *x, const double *y,
                               const double *z, const double *mass, double *ax,
                               double *ay, double *az,
                               std::size_t particle_count,
                               double gravitational_constant,
                               double epsilon_squared) {

  std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= particle_count) {
    return;
  }

  const double xi = x[i];
  const double yi = y[i];
  const double zi = z[i];

  double acceleration_x = 0.0;
  double acceleration_y = 0.0;
  double acceleration_z = 0.0;

  for (std::size_t j{0}; j < particle_count; ++j) {
    if (i == j) {
      continue;
    }

    // calc displacement vector
    const double dx = x[j] - xi;
    const double dy = y[j] - yi;
    const double dz = z[j] - zi;

    const double distance_squared =
        dx * dx + dy * dy + dz * dz + epsilon_squared;

    const double inverse_distance_cubed =
        1.0 / (distance_squared * std::sqrt(distance_squared));

    // calc gravitational contribution
    const double scale =
        gravitational_constant * mass[j] * inverse_distance_cubed;

    acceleration_x += dx * scale;
    acceleration_y += dy * scale;
    acceleration_z += dz * scale;
  }

  ax[i] = acceleration_x;
  ay[i] = acceleration_y;
  az[i] = acceleration_z;
}
} // namespace

namespace cuda::detail {

// keeping simualtion state resident on gpu, the standalone gravity_kernel doe
// the cpu->gpu->cpu trip
void launch_gravity_kernel(const double *x, const double *y, const double *z,
                           const double *mass, double *ax, double *ay,
                           double *az, std::size_t particle_count,
                           double gravitational_constant,
                           double epsilon_squared, cudaStream_t stream) {

  if (particle_count == 0) {
    return;
  }

  // ceiling division, so that the remainder can get its additional block, for
  // the mod, true evaluates to 1 and false to 0
  const std::size_t block_count = particle_count / THREADS_PER_BLOCK +
                                  (particle_count % THREADS_PER_BLOCK != 0);

  if (block_count > std::numeric_limits<unsigned int>::max()) {
    throw std::overflow_error("grid size of launch_gravity_kernel overflows");
  }

  gravity_kernel<<<static_cast<unsigned int>(block_count), THREADS_PER_BLOCK, 0,
                   stream>>>(x, y, z, mass, ax, ay, az, particle_count,
                             gravitational_constant, epsilon_squared);

  CUDA_CHECK(cudaGetLastError());
}

template <int BLOCK_SIZE>
__global__ void
gravity_tiled_kernel(const double *x, const double *y, const double *z,
                     const double *mass, double *ax, double *ay, double *az,
                     std::size_t particle_count, double gravitational_constant,
                     double epsilon_squared) {
  // shared memory to store a tile of the source particle data
  __shared__ double shared_x[BLOCK_SIZE];
  __shared__ double shared_y[BLOCK_SIZE];
  __shared__ double shared_z[BLOCK_SIZE];
  __shared__ double shared_mass[BLOCK_SIZE];

  const unsigned int local_id = threadIdx.x;

  const std::size_t target_id =
      static_cast<std::size_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
  /*
   * in the final block, a thread might be an inactive target, coz mostly we
   * launch more threads than needed, adn we cant return early coz all the
   * launched threads must rech the barrier synchronization, to avoid undefined
   * behaviour or hang where they wait for the remainig threads
   */
  const bool active_target = target_id < particle_count;

  double acceleration_x = 0.0;
  double acceleration_y = 0.0;
  double acceleration_z = 0.0;

  // accumulate gravitational contributions from all source particles
  double target_x = 0.0;
  double target_y = 0.0;
  double target_z = 0.0;

  // caching the  target values locally for reuse
  if (active_target) {
    target_x = x[target_id];
    target_y = y[target_id];
    target_z = z[target_id];
  }

  // iterate over all source particles in tile
  for (std::size_t tile_start = 0; tile_start < particle_count;
       tile_start += BLOCK_SIZE) {
    const std::size_t source_idx = tile_start + local_id;

    if (source_idx < particle_count) {
      shared_x[local_id] = x[source_idx];
      shared_y[local_id] = y[source_idx];
      shared_z[local_id] = z[source_idx];
      shared_mass[local_id] = mass[source_idx];
    }

    __syncthreads();

    // Number of valid source particles in this tile , to remove ambiguity about
    // which min to call, had to comment the prev impl out
    const std::size_t remaining = particle_count - tile_start;
    const unsigned int tile_count = static_cast<unsigned int>(
        remaining < BLOCK_SIZE ? remaining : BLOCK_SIZE);

    // const unsigned int tile_count = static_cast<unsigned int>(
    //     min(static_cast<std::size_t>(BLOCK_SIZE), particle_count -
    //     tile_start));

    if (active_target) {
      // iterate ovoer every valid source particle
      // we use tile_count, so that mayube in the final block, we do not read
      // outside the particle arrays
      for (unsigned int k = 0; k < tile_count; ++k) {
        const std::size_t j = tile_start + k;

        if (j == target_id) {
          continue;
        }

        const double dx = shared_x[k] - target_x;
        const double dy = shared_y[k] - target_y;
        const double dz = shared_z[k] - target_z;

        const double distance_squared =
            dx * dx + dy * dy + dz * dz + epsilon_squared;

        // coz of correctnes with that of cpu, 1/.. was use there also, to avoid
        // FLOP isssues,

        // const double inverse_distance = rsqrt(distance_squared);

        const double inverse_distance_cubed =
            1.0 / (distance_squared * std::sqrt(distance_squared));

        const double scale =
            gravitational_constant * shared_mass[k] * inverse_distance_cubed;

        acceleration_x += dx * scale;
        acceleration_y += dy * scale;
        acceleration_z += dz * scale;
      }
    }

    // we do not overwrite shared memory until every thread has
    // finished reading the current tile, Without this barrier, a fast thread
    // could start loading the next tile while another thread is still reading
    // the current tile
    __syncthreads();
  }

  if (active_target) {
    ax[target_id] = acceleration_x;
    ay[target_id] = acceleration_y;
    az[target_id] = acceleration_z;
  }
}

void launch_gravity_kernel_tiled(const double *x, const double *y,
                                 const double *z, const double *mass,
                                 double *ax, double *ay, double *az,
                                 std::size_t particle_count,
                                 double gravitational_constant,
                                 double epsilon_squared, cudaStream_t stream) {
  if (particle_count == 0) {
    return;
  }

  constexpr int BLOCK_SIZE = GRAVITY_TILE_SIZE;

  const std::size_t block_count =
      particle_count / BLOCK_SIZE + (particle_count % BLOCK_SIZE != 0);

  if (block_count > std::numeric_limits<unsigned int>::max()) {
    throw std::overflow_error("Grid dimension is too large");
  }

  const dim3 blockSize{BLOCK_SIZE};
  const dim3 gridSize{static_cast<unsigned int>(block_count)};

  gravity_tiled_kernel<BLOCK_SIZE><<<gridSize, blockSize, 0, stream>>>(
      x, y, z, mass, ax, ay, az, particle_count, gravitational_constant,
      epsilon_squared);

  CUDA_CHECK(cudaGetLastError());
}

} // namespace cuda::detail

std::vector<Vec3>
compute_accelerations_cuda(const std::vector<Particle> &particles,
                           const SimulationConfig &config) {
  validate_config(config);
  for (const Particle &particle : particles) {
    validate_particle(particle);
  }

  const std::size_t n = particles.size();
  if (n == 0) {
    return {};
  }

  // Host Side SoA-Structure of Array representation
  std::vector<double> x(n);
  std::vector<double> y(n);
  std::vector<double> z(n);
  std::vector<double> mass(n);
  /*
   * in out cpu implementation, we use Array of Structures, where each ach
   * Particle contains its position, velocity, acceleration and mass, so we have
   * to transform to SoA for CUDA impl
   */
  for (std::size_t i{0}; i < n; ++i) {
    x[i] = particles[i].position.x;
    y[i] = particles[i].position.y;
    z[i] = particles[i].position.z;
    mass[i] = particles[i].mass;
  }

  // allocate gpu memory
  cuda::DeviceBuffer<double> d_x(n);
  cuda::DeviceBuffer<double> d_y(n);
  cuda::DeviceBuffer<double> d_z(n);
  cuda::DeviceBuffer<double> d_mass(n);

  cuda::DeviceBuffer<double> d_ax(n);
  cuda::DeviceBuffer<double> d_ay(n);
  cuda::DeviceBuffer<double> d_az(n);

  const std::size_t bytes = n * sizeof(double);

  // copy data from host to device
  CUDA_CHECK(cudaMemcpy(d_x.get(), x.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y.get(), y.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_z.get(), z.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(d_mass.get(), mass.data(), bytes, cudaMemcpyHostToDevice));

  //   constexpr unsigned int threads_per_block = 256;
  //   const unsigned int blocks = ((n + threads_per_block - 1) /
  //   threads_per_block); const double epsilon_squared =
  //       config.softening_length * config.softening_length;
  //
  //   gravity_kernel<<<blocks, threads_per_block>>>(
  //       d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_ax.get(),
  //       d_ay.get(), d_az.get(), n, config.gravitational_constant,
  //       epsilon_squared);
  //'
  const double epsilon_squared =
      config.softening_length * config.softening_length;

  cuda::detail::launch_gravity_kernel(
      d_x.get(), d_y.get(), d_z.get(), d_mass.get(), d_ax.get(), d_ay.get(),
      d_az.get(), n, config.gravitational_constant, epsilon_squared, nullptr);

  // checks errors associated with jernel launch such as invalid launch
  // config
  // CUDA_CHECK(cudaGetLastError());

  // wait for the gpu to finish executing the kernel and reports execution
  // errors
  CUDA_CHECK(cudaDeviceSynchronize());

  // copy from device to host back
  std::vector<double> ax(n);
  std::vector<double> ay(n);
  std::vector<double> az(n);

  CUDA_CHECK(cudaMemcpy(ax.data(), d_ax.get(), n * sizeof(double),
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(ay.data(), d_ay.get(), n * sizeof(double),
                        cudaMemcpyDeviceToHost));

  CUDA_CHECK(cudaMemcpy(az.data(), d_az.get(), n * sizeof(double),
                        cudaMemcpyDeviceToHost));

  // reconstruct vec3
  std::vector<Vec3> accelerations(n);
  for (std::size_t i{0}; i < n; ++i) {
    accelerations[i] = Vec3{ax[i], ay[i], az[i]};
    if (!accelerations[i].is_finite()) {
      throw std::overflow_error(
          "[CUDA] This gravitational acceleration is not finite");
    }
  }

  return accelerations;
}

} // namespace nbody
