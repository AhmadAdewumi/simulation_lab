
#include <cstddef>
#include <driver_types.h>
namespace nbody::cuda::detail {

void launch_gravity_kernel(double *x, double *y, double *z, double* mass,
                           double *ax, double *ay, double *az,
                           std::size_t particle_count,
                           double gravitational_constant,
                           double epsilon_squared, cudaStream_t stream);

}
