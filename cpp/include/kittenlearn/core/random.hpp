#pragma once
#include <cstdint>
#include <random>
namespace kittenlearn {
class Random {
public:
  explicit Random(std::uint32_t seed = 0) : engine_(seed) {}
  std::mt19937 &engine() noexcept { return engine_; }

private:
  std::mt19937 engine_;
};
} // namespace kittenlearn
