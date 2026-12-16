
#include "../../include/nbody/simulation.hpp"
#include "../../include/nbody/cuda/gpu_simulation.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void compare_value(
    double cpu,
    double gpu,
    const char* description) {

    constexpr double absolute_tolerance = 1e-10;
    constexpr double relative_tolerance = 1e-9;

    const double error = std::abs(cpu - gpu);

    const double tolerance =
        absolute_tolerance + relative_tolerance * std::abs(cpu);

    if (!std::isfinite(gpu) || error > tolerance) {
        std::cerr
            << description
            << ": CPU = " << cpu
            << ", GPU = " << gpu
            << ", error = " << error
            << ", tolerance = " << tolerance
            << '\n';

        throw std::runtime_error("CPU/GPU numerical mismatch");
    }
}

void compare_particles(
    const std::vector<nbody::Particle>& cpu,
    const std::vector<nbody::Particle>& gpu) {

    require(cpu.size() == gpu.size(), "Particle count mismatch");

    for (std::size_t i = 0; i < cpu.size(); ++i) {

        const auto& a = cpu[i];
        const auto& b = gpu[i];

        compare_value(a.position.x, b.position.x, "Position X");
        compare_value(a.position.y, b.position.y, "Position Y");
        compare_value(a.position.z, b.position.z, "Position Z");

        compare_value(a.velocity.x, b.velocity.x, "Velocity X");
        compare_value(a.velocity.y, b.velocity.y, "Velocity Y");
        compare_value(a.velocity.z, b.velocity.z, "Velocity Z");

        compare_value(
            a.acceleration.x, b.acceleration.x, "Acceleration X");

        compare_value(
            a.acceleration.y, b.acceleration.y, "Acceleration Y");

        compare_value(
            a.acceleration.z, b.acceleration.z, "Acceleration Z");

        compare_value(a.mass, b.mass, "Mass");
    }
}

void test_gpu_velocity_verlet() {

    using namespace nbody;

    SimulationConfig config;
    config.gravitational_constant = 1.0;
    config.softening_length = 0.01;
    config.time_step = 0.001;

    std::vector<Particle> particles{
        {Vec3{-1.0,  0.0,  0.0}, Vec3{ 0.0, -0.5,  0.0}, {}, 1.0},
        {Vec3{ 1.0,  0.0,  0.0}, Vec3{ 0.0,  0.5,  0.0}, {}, 1.0},
        {Vec3{ 0.0,  2.0,  0.0}, Vec3{-0.2,  0.0,  0.0}, {}, 0.5},
        {Vec3{ 0.0, -2.0,  0.0}, Vec3{ 0.2,  0.0,  0.0}, {}, 0.5},
        {Vec3{ 3.0,  1.0,  0.5}, Vec3{ 0.0,  0.1,  0.0}, {}, 0.8}
    };

    Simulation cpu_simulation(particles, config);

    GpuSimulation gpu_simulation(particles, config);

    // Verify initial state and initial acceleration.
    compare_particles(
        cpu_simulation.particles(),
        gpu_simulation.transfer_particles_to_cpu()
    );

    constexpr std::size_t steps = 100;

    cpu_simulation.run(steps);
    gpu_simulation.run(steps);

    // This transfer also waits for queued GPU execution to complete.
    const std::vector<Particle> gpu_particles =
        gpu_simulation.transfer_particles_to_cpu();

    compare_particles(cpu_simulation.particles(), gpu_particles);

    require(
        gpu_simulation.particle_count() == particles.size(),
        "GPU particle count mismatch"
    );

    require(
        gpu_simulation.step_count() == steps,
        "GPU step count mismatch"
    );

    require(
        cpu_simulation.step_count() == gpu_simulation.step_count(),
        "CPU/GPU step count mismatch"
    );

    compare_value(
        cpu_simulation.elapsed_time(),
        gpu_simulation.elapsed_time(),
        "Elapsed time"
    );

    std::cout << "[PASS] GPU Velocity Verlet matches CPU reference\n";
}

void test_empty_simulation() {

    using namespace nbody;

    SimulationConfig config;

    Simulation cpu({}, config);
    GpuSimulation gpu({}, config);

    cpu.run(5);
    gpu.run(5);

    require(gpu.particle_count() == 0, "Empty GPU simulation is not empty");

    require(gpu.step_count() == 5, "Empty GPU step count mismatch");

    require(
        gpu.transfer_particles_to_cpu().empty(),
        "Empty GPU simulation returned particles"
    );

    compare_value(
        cpu.elapsed_time(),
        gpu.elapsed_time(),
        "Empty simulation elapsed time"
    );

    std::cout << "[PASS] Empty GPU simulation\n";
}

} // namespace

int main() {

    try {
        test_gpu_velocity_verlet();
        test_empty_simulation();

        std::cout << "\nAll GPU simulation tests passed.\n";

        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "\nGPU simulation test failed: "
                  << error.what() << '\n';

        return 1;
    }
}
