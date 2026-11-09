#pragma once
#include <cmath>
#include <kittenlearn/ops.hpp>
namespace kittenlearn::nn {
template <class T = float> class Linear {
public:
  Tensor<T> W, b;
  Linear(int in_features, int out_features, std::uint32_t seed = 0) {
    if (in_features <= 0 || out_features <= 0)
      throw std::invalid_argument("feature counts must be positive");
    Random rng(seed);
    W = Tensor<T>(
        kernels::Cpu<T>::random_normal({static_cast<std::size_t>(in_features),
                                        static_cast<std::size_t>(out_features)},
                                       std::sqrt(T(2) / T(in_features)), rng),
        true);
    b = Tensor<T>(Shape{1, static_cast<std::size_t>(out_features)}, true);
  }
  Tensor<T> forward(const Tensor<T> &x) const { return matmul(x, W) + b; }
};
} // namespace kittenlearn::nn
