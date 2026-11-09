#pragma once
#include <cmath>
#include <stdexcept>
namespace kittenlearn::detail {
inline void validate_descent(double rate, int iterations) {
  if (!std::isfinite(rate) || rate <= 0 || iterations <= 0)
    throw std::invalid_argument(
        "learning_rate and iterations must be positive");
}
} // namespace kittenlearn::detail
