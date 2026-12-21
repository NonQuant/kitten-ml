#pragma once
#include <cmath>
#include <stdexcept>
namespace kittenlearn::detail {
inline void validate_descent(double rate, int iterations, double l2) {
  if (!std::isfinite(rate) || rate <= 0 || iterations <= 0)
    throw std::invalid_argument(
        "learning_rate and iterations must be positive");
  if (!std::isfinite(l2) || l2 < 0)
    throw std::invalid_argument("l2 must be finite and non-negative");
}
} // namespace kittenlearn::detail
