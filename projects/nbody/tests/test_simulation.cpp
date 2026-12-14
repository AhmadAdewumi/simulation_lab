
#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "../include/nbody/diagnostics.hpp"
#include "../include/nbody/gravity.hpp"
#include "../include/nbody/integrator.hpp"
#include "../include/nbody/particle.hpp"
#include "../include/nbody/simulation.hpp"
#include "../include/nbody/simulation_config.hpp"
#include "../include/nbody/validation.hpp"

// #include "../include/nbody/vec3.hpp"

using namespace nbody;

TEST(Vec3Tests, Addition) {
  const Vec3 a{1.0, 2.0, 3.0};
  const Vec3 b{4.0, 5.0, 6.0};

  const Vec3 result = a + b;

  EXPECT_DOUBLE_EQ(result.x, 5.0);
  EXPECT_DOUBLE_EQ(result.y, 7.0);
  EXPECT_DOUBLE_EQ(result.z, 9.0);
}

TEST(Vec3Tests, Subtraction) {
  const Vec3 a{1.0, 2.0, 3.0};
  const Vec3 b{4.0, 5.0, 6.0};

  const Vec3 result = a - b;

  EXPECT_DOUBLE_EQ(result.x, -3.0);
  EXPECT_DOUBLE_EQ(result.y, -3.0);
  EXPECT_DOUBLE_EQ(result.z, -3.0);
}

TEST(Vec3Tests, ScalarMultiplication) {
  const Vec3 a{1.0, 2.0, 3.0};

  const Vec3 result = 2.0 * a;

  EXPECT_DOUBLE_EQ(result.x, 2.0);
  EXPECT_DOUBLE_EQ(result.y, 4.0);
  EXPECT_DOUBLE_EQ(result.z, 6.0);
}

TEST(Vec3Tests, DotProduct) {
  const Vec3 a{1.0, 2.0, 3.0};
  const Vec3 b{4.0, 5.0, 6.0};

  EXPECT_DOUBLE_EQ(a.dot(b), 32.0);
}

TEST(Vec3Tests, Norm) {
  const Vec3 a{1.0, 2.0, 3.0};

  EXPECT_NEAR(a.norm(), std::sqrt(14.0), 1e-12);
}

TEST(Vec3Tests, DivisionByZeroThrows) {
  const Vec3 a{1.0, 2.0, 3.0};

  EXPECT_THROW(a / 0.0, std::domain_error);
}

TEST(ParticleTests, DefaultParticleIsValid) {
  const Particle particle{};

  EXPECT_NO_THROW(validate_particle(particle));
}

TEST(ParticleTests, RejectsNonPositiveMass) {
  Particle particle{};
  particle.mass = 0.0;

  EXPECT_THROW(validate_particle(particle), std::invalid_argument);
}

TEST(ParticleTests, RejectsNonFinitePosition) {
  Particle particle{};
  particle.position.x = std::numeric_limits<double>::infinity();

  EXPECT_THROW(validate_particle(particle), std::invalid_argument);
}

TEST(ConfigTests, DefaultConfigIsValid) {
  const SimulationConfig config{};

  EXPECT_NO_THROW(validate_config(config));
}

TEST(ConfigTests, RejectsNegativeGravity) {
  SimulationConfig config{};
  config.gravitational_constant = -1.0;

  EXPECT_THROW(validate_config(config), std::invalid_argument);
}

TEST(ConfigTests, RejectsZeroSoftening) {
  SimulationConfig config{};
  config.softening_length = 0.0;

  EXPECT_THROW(validate_config(config), std::invalid_argument);
}

TEST(ConfigTests, RejectsNonPositiveTimeStep) {
  SimulationConfig config{};
  config.time_step = -0.01;

  EXPECT_THROW(validate_config(config), std::invalid_argument);
}

//------------------------------------------------
// -------------------------------------------

TEST(GravityTests, EmptyParticleCollectionReturnsEmptyResult) {
  const std::vector<Particle> particles{};
  const SimulationConfig config{};

  const auto accelerations = compute_accelerations(particles, config);

  EXPECT_TRUE(accelerations.empty());
}

TEST(GravityTests, SingleParticleHasZeroAcceleration) {
  const std::vector<Particle> particles{
      Particle{.position = Vec3{5.0, 2.0, 1.0},
               .velocity = Vec3{},
               .acceleration = Vec3{},
               .mass = 10.0}};

  const auto accelerations =
      compute_accelerations(particles, SimulationConfig{});

  ASSERT_EQ(accelerations.size(), 1);

  EXPECT_DOUBLE_EQ(accelerations[0].x, 0.0);
  EXPECT_DOUBLE_EQ(accelerations[0].y, 0.0);
  EXPECT_DOUBLE_EQ(accelerations[0].z, 0.0);
}

TEST(GravityTests, TwoParticlesAccelerateTowardsEachOther) {
  SimulationConfig config{};
  config.gravitational_constant = 1.0;
  config.softening_length = 0.5;

  const std::vector<Particle> particles{
      Particle{.position = Vec3{0.0, 0.0, 0.0}, .mass = 2.0},
      Particle{.position = Vec3{2.0, 0.0, 0.0}, .mass = 3.0}};

  const auto accelerations = compute_accelerations(particles, config);

  ASSERT_EQ(accelerations.size(), 2);

  const double denominator = 4.25 * std::sqrt(4.25);

  EXPECT_NEAR(accelerations[0].x, 6.0 / denominator, 1e-12);

  EXPECT_NEAR(accelerations[1].x, -4.0 / denominator, 1e-12);

  EXPECT_NEAR(accelerations[0].y, 0.0, 1e-12);
  EXPECT_NEAR(accelerations[0].z, 0.0, 1e-12);
}

TEST(GravityTests, CoincidentParticlesProduceFiniteAcceleration) {
  SimulationConfig config{};

  const std::vector<Particle> particles{
      Particle{.position = Vec3{1.0, 1.0, 1.0}, .mass = 2.0},
      Particle{.position = Vec3{1.0, 1.0, 1.0}, .mass = 3.0}};

  const auto accelerations = compute_accelerations(particles, config);

  ASSERT_EQ(accelerations.size(), 2);

  EXPECT_TRUE(accelerations[0].is_finite());
  EXPECT_TRUE(accelerations[1].is_finite());

  EXPECT_DOUBLE_EQ(accelerations[0].norm(), 0.0);
  EXPECT_DOUBLE_EQ(accelerations[1].norm(), 0.0);
}

TEST(GravityTests, AccelerationIsIndependentOfTargetMass) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      Particle{.position = Vec3{0.0, 0.0, 0.0}, .mass = 2.0},
      Particle{.position = Vec3{1.0, 0.0, 0.0}, .mass = 3.0}};

  const auto original = compute_accelerations(particles, config);

  particles[0].mass = 100.0;

  const auto modified = compute_accelerations(particles, config);

  EXPECT_DOUBLE_EQ(original[0].x, modified[0].x);
  EXPECT_DOUBLE_EQ(original[0].y, modified[0].y);
  EXPECT_DOUBLE_EQ(original[0].z, modified[0].z);
}

//------ integrator ----
static Particle make_particle(Vec3 position, Vec3 velocity, double mass) {
  Particle particle{};
  particle.position = position;
  particle.velocity = velocity;
  particle.mass = mass;
  return particle;
}

TEST(IntegratorTests, InitializesParticleAccelerations) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{}, 2.0),
      make_particle(Vec3{2.0, 0.0, 0.0}, Vec3{}, 3.0)};

  initialize_accelerations(particles, config);

  EXPECT_GT(particles[0].acceleration.x, 0.0);
  EXPECT_LT(particles[1].acceleration.x, 0.0);
}

TEST(IntegratorTests, SingleParticleMovesAtConstantVelocity) {
  SimulationConfig config{};
  config.time_step = 0.1;

  std::vector<Particle> particles{
      make_particle(Vec3{1.0, 2.0, 3.0}, Vec3{1.0, -2.0, 0.5}, 5.0)};

  initialize_accelerations(particles, config);
  velocity_verlet_step(particles, config);

  ASSERT_EQ(particles.size(), 1);

  EXPECT_NEAR(particles[0].position.x, 1.1, 1e-12);
  EXPECT_NEAR(particles[0].position.y, 1.8, 1e-12);
  EXPECT_NEAR(particles[0].position.z, 3.05, 1e-12);

  EXPECT_NEAR(particles[0].velocity.x, 1.0, 1e-12);
  EXPECT_NEAR(particles[0].velocity.y, -2.0, 1e-12);
  EXPECT_NEAR(particles[0].velocity.z, 0.5, 1e-12);
}

TEST(IntegratorTests, UpdatesAccelerationAtNewPositions) {
  SimulationConfig config{};
  config.time_step = 0.01;

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{}, 2.0),
      make_particle(Vec3{2.0, 0.0, 0.0}, Vec3{}, 3.0)};

  initialize_accelerations(particles, config);

  velocity_verlet_step(particles, config);

  const auto expected_accelerations = compute_accelerations(particles, config);

  ASSERT_EQ(particles.size(), expected_accelerations.size());

  for (std::size_t i = 0; i < particles.size(); ++i) {
    EXPECT_NEAR(particles[i].acceleration.x, expected_accelerations[i].x,
                1e-12);

    EXPECT_NEAR(particles[i].acceleration.y, expected_accelerations[i].y,
                1e-12);

    EXPECT_NEAR(particles[i].acceleration.z, expected_accelerations[i].z,
                1e-12);
  }
}

TEST(IntegratorTests, EmptySystemCanAdvance) {
  SimulationConfig config{};
  std::vector<Particle> particles{};

  initialize_accelerations(particles, config);

  EXPECT_NO_THROW(velocity_verlet_step(particles, config));

  EXPECT_TRUE(particles.empty());
}

// simulation engine

TEST(SimulationTests, ConstructorInitializesAccelerations) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{}, 2.0),
      make_particle(Vec3{2.0, 0.0, 0.0}, Vec3{}, 3.0)};

  Simulation simulation{std::move(particles), config};

  EXPECT_GT(simulation.particles()[0].acceleration.x, 0.0);
  EXPECT_LT(simulation.particles()[1].acceleration.x, 0.0);

  EXPECT_EQ(simulation.step_count(), 0);
  EXPECT_DOUBLE_EQ(simulation.elapsed_time(), 0.0);
}

TEST(SimulationTests, StepAdvancesSimulationTime) {
  SimulationConfig config{};
  config.time_step = 0.01;

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{1.0, 0.0, 0.0}, 1.0)};

  Simulation simulation{std::move(particles), config};

  simulation.step();

  EXPECT_EQ(simulation.step_count(), 1);
  EXPECT_NEAR(simulation.elapsed_time(), 0.01, 1e-12);
  EXPECT_NEAR(simulation.particles()[0].position.x, 0.01, 1e-12);
}

TEST(SimulationTests, RunAdvancesMultipleSteps) {
  SimulationConfig config{};
  config.time_step = 0.01;

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{1.0, 0.0, 0.0}, 1.0)};

  Simulation simulation{std::move(particles), config};

  simulation.run(100);

  EXPECT_EQ(simulation.step_count(), 100);
  EXPECT_NEAR(simulation.elapsed_time(), 1.0, 1e-12);
  EXPECT_NEAR(simulation.particles()[0].position.x, 1.0, 1e-12);
}

TEST(SimulationTests, ZeroStepsDoesNotChangeState) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{1.0, 2.0, 3.0}, Vec3{}, 1.0)};

  Simulation simulation{std::move(particles), config};

  simulation.run(0);

  EXPECT_EQ(simulation.step_count(), 0);
  EXPECT_DOUBLE_EQ(simulation.elapsed_time(), 0.0);
  EXPECT_DOUBLE_EQ(simulation.particles()[0].position.x, 1.0);
}

TEST(SimulationTests, EmptySimulationCanRun) {
  SimulationConfig config{};

  Simulation simulation{{}, config};

  EXPECT_NO_THROW(simulation.run(10));

  EXPECT_TRUE(simulation.particles().empty());
  EXPECT_EQ(simulation.step_count(), 10);
  EXPECT_NEAR(simulation.elapsed_time(), 0.01, 1e-12);
}

// TEST(SimulationTests, ConstructorRejectsInvalidConfiguration) {
//     SimulationConfig config{};
//     config.time_step = 0.0;
//
//     EXPECT_THROW(
//         Simulation{{}, config},
//         std::invalid_argument
//     );
// }

// cross product

TEST(Vec3Tests, CrossProduct) {
  const Vec3 a{1.0, 0.0, 0.0};
  const Vec3 b{0.0, 2.0, 0.0};

  const Vec3 result = a.cross(b);

  EXPECT_DOUBLE_EQ(result.x, 0.0);
  EXPECT_DOUBLE_EQ(result.y, 0.0);
  EXPECT_DOUBLE_EQ(result.z, 2.0);
}

/// for the diagnostics

TEST(DiagnosticsTests, EmptySystemHasZeroDiagnostics) {
  const SimulationConfig config{};

  const auto result = compute_diagnostics({}, config);

  EXPECT_DOUBLE_EQ(result.kinetic_energy, 0.0);
  EXPECT_DOUBLE_EQ(result.potential_energy, 0.0);
  EXPECT_DOUBLE_EQ(result.total_energy, 0.0);

  EXPECT_DOUBLE_EQ(result.linear_momentum.norm(), 0.0);
  EXPECT_DOUBLE_EQ(result.angular_momentum.norm(), 0.0);
}

TEST(DiagnosticsTests, CalculatesKineticEnergy) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{}, Vec3{3.0, 0.0, 0.0}, 2.0)};

  const auto result = compute_diagnostics(particles, config);

  // K = 0.5 * 2 * 3^2 = 9
  EXPECT_DOUBLE_EQ(result.kinetic_energy, 9.0);
}

TEST(DiagnosticsTests, CalculatesSoftenedPotentialEnergy) {
  SimulationConfig config{};
  config.gravitational_constant = 1.0;
  config.softening_length = 0.5;

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{}, 2.0),
      make_particle(Vec3{2.0, 0.0, 0.0}, Vec3{}, 3.0)};

  const auto result = compute_diagnostics(particles, config);

  // U = -G * m1 * m2 / sqrt(r^2 + epsilon^2)
  const double expected = -6.0 / std::sqrt(4.25);

  EXPECT_NEAR(result.potential_energy, expected, 1e-12);
}

TEST(DiagnosticsTests, CalculatesTotalEnergy) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{0.0, 0.0, 0.0}, Vec3{3.0, 0.0, 0.0}, 2.0),
      make_particle(Vec3{2.0, 0.0, 0.0}, Vec3{}, 3.0)};

  const auto result = compute_diagnostics(particles, config);

  EXPECT_NEAR(result.total_energy,
              result.kinetic_energy + result.potential_energy, 1e-12);
}

TEST(DiagnosticsTests, CalculatesLinearMomentum) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{}, Vec3{2.0, 0.0, 0.0}, 3.0),
      make_particle(Vec3{}, Vec3{-1.0, 0.0, 0.0}, 2.0)};

  const auto result = compute_diagnostics(particles, config);

  // P = (3 * 2) + (2 * -1) = 4
  EXPECT_DOUBLE_EQ(result.linear_momentum.x, 4.0);
  EXPECT_DOUBLE_EQ(result.linear_momentum.y, 0.0);
  EXPECT_DOUBLE_EQ(result.linear_momentum.z, 0.0);
}

TEST(DiagnosticsTests, CalculatesAngularMomentum) {
  SimulationConfig config{};

  std::vector<Particle> particles{
      make_particle(Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 2.0, 0.0}, 3.0)};

  const auto result = compute_diagnostics(particles, config);

  // L = m * (r x v) = 3 * (0, 0, 2)
  EXPECT_DOUBLE_EQ(result.angular_momentum.x, 0.0);
  EXPECT_DOUBLE_EQ(result.angular_momentum.y, 0.0);
  EXPECT_DOUBLE_EQ(result.angular_momentum.z, 6.0);
}

TEST(DiagnosticsTests, CalculatesRelativeEnergyError) {
  const double error = relative_energy_error(-9.9, -10.0);

  EXPECT_NEAR(error, 0.01, 1e-12);
}

TEST(DiagnosticsTests, RejectsZeroInitialEnergy) {
  EXPECT_THROW(relative_energy_error(1.0, 0.0), std::domain_error);
}

///----------

TEST(OrbitalValidationTests, TwoBodyOrbitReturnsNearInitialPositions) {
  constexpr double G = 1.0;
  constexpr double epsilon = 0.01;
  constexpr double separation = 1.0;

  constexpr double mass1 = 1.0;
  constexpr double mass2 = 2.0;

  constexpr double pi = 3.14159265358979323846;

  const double total_mass = mass1 + mass2;

  const double softened_distance_squared =
      separation * separation + epsilon * epsilon;

  const double omega_squared =
      G * total_mass / std::pow(softened_distance_squared, 1.5);

  const double omega = std::sqrt(omega_squared);

  const double relative_speed = omega * separation;

  const double orbital_period = 2.0 * pi / omega;

  nbody::SimulationConfig config{};
  config.gravitational_constant = G;
  config.softening_length = epsilon;
  config.time_step = orbital_period / 1000.0;

  std::vector<nbody::Particle> particles(2);

  particles[0].mass = mass1;
  particles[1].mass = mass2;

  // Initial positions: centre of mass at the origin.
  particles[0].position = {-mass2 / total_mass * separation, 0.0, 0.0};

  particles[1].position = {mass1 / total_mass * separation, 0.0, 0.0};

  // Initial velocities: opposite tangential directions.
  particles[0].velocity = {0.0, -mass2 / total_mass * relative_speed, 0.0};

  particles[1].velocity = {0.0, mass1 / total_mass * relative_speed, 0.0};

  const auto initial_particles = particles;

  nbody::Simulation simulation(particles, config);

  const auto initial_diagnostics =
      nbody::compute_diagnostics(simulation.particles(), config);

  // Integrate for exactly 1000 steps = one orbital period.
  simulation.run(1000);

  const auto &final_particles = simulation.particles();

  const auto final_diagnostics =
      nbody::compute_diagnostics(final_particles, config);

  // Both particles should return close to their initial positions.
  EXPECT_LT(
      (final_particles[0].position - initial_particles[0].position).norm(),
      1e-4);

  EXPECT_LT(
      (final_particles[1].position - initial_particles[1].position).norm(),
      1e-4);

  // Total energy should remain approximately conserved.
  EXPECT_LT(relative_energy_error(final_diagnostics.total_energy,
                                  initial_diagnostics.total_energy),
            1e-6);

  // Linear momentum should remain approximately conserved.
  EXPECT_LT(
      (final_diagnostics.linear_momentum - initial_diagnostics.linear_momentum)
          .norm(),
      1e-10);

  // Angular momentum should remain approximately conserved.
  EXPECT_LT((final_diagnostics.angular_momentum -
             initial_diagnostics.angular_momentum)
                .norm(),
            1e-10);

  EXPECT_EQ(simulation.step_count(), 1000);
}

//----
// 
// TEST(OrbitalValidationTests, VelocityVerletShowsSecondOrderConvergence) {
//   constexpr double G = 1.0;
//   constexpr double epsilon = 0.01;
//   constexpr double separation = 1.0;
// 
//   constexpr double mass1 = 1.0;
//   constexpr double mass2 = 2.0;
// 
//   constexpr double pi = 3.14159265358979323846;
// 
//   const double total_mass = mass1 + mass2;
// 
//   const double softened_distance_squared =
//       separation * separation + epsilon * epsilon;
// 
//   const double omega_squared =
//       G * total_mass / std::pow(softened_distance_squared, 1.5);
// 
//   const double omega = std::sqrt(omega_squared);
//   const double orbital_period = 2.0 * pi / omega;
// 
//   const double relative_speed = omega * separation;
// 
//   std::vector<nbody::Particle> initial_particles(2);
// 
//   initial_particles[0].position = {-mass2 / total_mass * separation, 0.0, 0.0};
// 
//   initial_particles[1].position = {mass1 / total_mass * separation, 0.0, 0.0};
// 
//   initial_particles[0].velocity = {0.0, -mass2 / total_mass * relative_speed,
//                                    0.0};
// 
//   initial_particles[1].velocity = {0.0, mass1 / total_mass * relative_speed,
//                                    0.0};
// 
//   const std::vector<std::size_t> resolutions = {100, 200, 400, 800};
// 
//   std::vector<double> errors;
// 
//   for (const std::size_t steps_per_orbit : resolutions) {
//     nbody::SimulationConfig config{};
//     config.gravitational_constant = G;
//     config.softening_length = epsilon;
//     config.time_step = orbital_period / static_cast<double>(steps_per_orbit);
// 
//     nbody::Simulation simulation(initial_particles, config);
// 
//     simulation.run(steps_per_orbit);
// 
//     const auto &final_particles = simulation.particles();
// 
//     const double error1 =
//         (final_particles[0].position - initial_particles[0].position).norm();
// 
//     const double error2 =
//         (final_particles[1].position - initial_particles[1].position).norm();
// 
//     errors.push_back(std::max(error1, error2));
//   }

  // Each timestep reduction should substantially reduce global error.
//   for (std::size_t i = 0; i + 1 < errors.size(); ++i) {
//     ASSERT_GT(errors[i], 0.0);
//     ASSERT_GT(errors[i + 1], 0.0);
// 
//     const double convergence_ratio = errors[i] / errors[i + 1];
// 
//     EXPECT_GT(convergence_ratio, 3.0)
//         << "Convergence ratio between " << resolutions[i] << " and "
//         << resolutions[i + 1] << " steps per orbit was " << convergence_ratio;
//   }
// }
