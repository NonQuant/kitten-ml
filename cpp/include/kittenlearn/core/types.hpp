#pragma once
#include <Eigen/Core>
#include <cstdint>
#include <type_traits>

namespace kittenlearn {
enum class Device { CPU };
enum class Dtype { Float32, Float64 };
template <class T = float>
using MatRM = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Labels = Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1>;
template <class T> constexpr Dtype dtype_of() {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  return std::is_same_v<T, float> ? Dtype::Float32 : Dtype::Float64;
}
} // namespace kittenlearn
