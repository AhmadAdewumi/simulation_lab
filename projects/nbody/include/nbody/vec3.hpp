#pragma once

#include <cmath>
#include <stdexcept>
namespace nbody {

struct Vec3 {
  double x{0.0};
  double y{0.0};
  double z{0.0};

  constexpr Vec3() = default;

  constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

  constexpr Vec3 operator+(const Vec3 &other) const {
    return {x + other.x, y + other.y, z + other.z};
  }
  constexpr Vec3 operator-(const Vec3 &other) const {
    return {x - other.x, y - other.y, z - other.z};
  }

  //-- this won't work here, Vec3 result = 2.0 * vector;, external operao*
  // handles this case
  constexpr Vec3 operator*(double scalar) const {
    return {x * scalar, y * scalar, z * scalar};
  }

  constexpr Vec3 operator/(double scalar) const {
    if (scalar == 0) {
      throw std::domain_error("Cannot divide by 0 for division operation");
    }
    return {x / scalar, y / scalar, z / scalar};
  }

  constexpr Vec3 &operator+=(const Vec3 &other) {
    x += other.x;
    y += other.y;
    z += other.z;
    return *this;
  }

  constexpr Vec3 &operator-=(const Vec3 &other) {
    x -= other.x;
    y -= other.y;
    z -= other.z;
    return *this;
  }
  constexpr double dot(const Vec3 &other) const {
    return x * other.x + y * other.y + z * other.z;
  }

  // calculates squared vector magnitude
  constexpr double squared_norm() const { return dot(*this); }

  constexpr double norm() const { return std::sqrt(squared_norm()); }

  // checks for NaN and infinity to avoid data corruption
  bool is_finite() const {
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
  }

  constexpr Vec3 cross(const Vec3 &other) const {
    return {y * other.z - z * other.y, z * other.x - x * other.z,
            x * other.y - y * other.x};
  }
};

constexpr Vec3 operator*(double scalar, const Vec3 &vector) {
  return vector * scalar;
}

} // namespace nbody
