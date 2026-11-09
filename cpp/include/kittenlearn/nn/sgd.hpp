#pragma once
#include <cmath>
#include <kittenlearn/tensor.hpp>
namespace kittenlearn::nn {
template <class T = float> class SGD {
public:
  SGD(std::vector<Tensor<T>> parameters, T learning_rate)
      : parameters_(std::move(parameters)), rate_(learning_rate) {
    if (!std::isfinite(rate_) || rate_ <= 0)
      throw std::invalid_argument("learning rate must be positive");
    for (const auto &p : parameters_)
      if (!p || !p.requires_grad() || !p.is_leaf())
        throw std::invalid_argument(
            "optimizer parameters must be gradient-requiring leaves");
  }
  void step() {
    for (auto &p : parameters_)
      if (p.has_grad())
        kernels::Cpu<T>::sgd(p.mutable_buffer(), p.grad_buffer(), rate_);
  }
  void zero_grad() const {
    for (const auto &p : parameters_)
      p.zero_grad();
  }

private:
  std::vector<Tensor<T>> parameters_;
  T rate_;
};
} // namespace kittenlearn::nn
