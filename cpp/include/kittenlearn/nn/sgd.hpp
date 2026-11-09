#pragma once
#include <cmath>
#include <kittenlearn/tensor.hpp>
namespace kittenlearn::nn {
template <class T>
void validate_parameters(const std::vector<Tensor<T>> &parameters) {
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const auto &p = parameters[i];
    if (!p || !p.requires_grad() || !p.is_leaf())
      throw std::invalid_argument(
          "optimizer parameters must be gradient-requiring leaves");
    for (std::size_t j = 0; j < i; ++j)
      if (p.same_as(parameters[j]))
        throw std::invalid_argument("duplicate optimizer parameter");
  }
}
template <class T = float> class SGD {
public:
  SGD(std::vector<Tensor<T>> parameters, T learning_rate, T momentum = T(0),
      T weight_decay = T(0))
      : parameters_(std::move(parameters)), rate_(learning_rate),
        momentum_(momentum), decay_(weight_decay),
        velocity_(parameters_.size()) {
    if (!std::isfinite(rate_) || rate_ <= 0 || !std::isfinite(momentum_) ||
        momentum_ < 0 || momentum_ >= 1 || !std::isfinite(decay_) || decay_ < 0)
      throw std::invalid_argument("invalid SGD hyperparameters");
    validate_parameters(parameters_);
  }
  void step() {
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
      auto &p = parameters_[i];
      if (!p.has_grad())
        continue;
      if (!velocity_[i])
        velocity_[i] = kernels::Cpu<T>::filled(p.shape(), T(0));
      kernels::Cpu<T>::sgd_step(p.mutable_buffer(), p.grad_buffer(),
                                *velocity_[i], rate_, momentum_, decay_);
    }
  }
  void zero_grad() const {
    for (const auto &p : parameters_)
      p.zero_grad();
  }

private:
  std::vector<Tensor<T>> parameters_;
  T rate_, momentum_, decay_;
  std::vector<std::optional<kernels::Array<T>>> velocity_;
};
} // namespace kittenlearn::nn
