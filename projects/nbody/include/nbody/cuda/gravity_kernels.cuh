
#include <cstddef>
#include <cuda_runtime_api.h>

namespace nbody::cuda::detail {

void launch_gravity_kernel(const double *x, const double *y, const double *z,
                           const double *mass, double *ax, double *ay,
                           double *az, std::size_t particle_count,
                           double gravitational_constant,
                           double epsilon_squared, cudaStream_t stream);

void launch_gravity_kernel_tiled(const double *x, const double *y,
                                 const double *z, const double *mass,
                                 double *ax, double *ay, double *az,
                                 std::size_t particle_count,
                                 double gravitational_constant,
                                 double epsilon_squared, cudaStream_t stream);

} // namespace nbody::cuda::detail
