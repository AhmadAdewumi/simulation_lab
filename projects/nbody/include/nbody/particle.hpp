#pragma once

#include "vec3.hpp"

namespace nbody {
struct Particle {
  Vec3 position{};
  Vec3 velocity{};
  Vec3 acceleration{};
  
  double mass{1.0};
};

} // namespace nbody
