#pragma once
#include <kittenlearn/nn/sgd.hpp>
namespace kittenlearn::nn {
template <class T = float> class Adam {
  struct State {
    kernels::Array<T> first, second;
    std::uint64_t step = 0;
    explicit State(Shape shape)
        : first(kernels::Cpu<T>::filled(shape, T(0))),
          second(kernels::Cpu<T>::filled(shape, T(0))) {}
  };

public:
  Adam(std::vector<Tensor<T>> parameters, T learning_rate = T(0.001),
       T beta1 = T(0.9), T beta2 = T(0.999), T epsilon = T(1e-8),
       T weight_decay = T(0))
      : parameters_(std::move(parameters)), rate_(learning_rate), beta1_(beta1),
        beta2_(beta2), epsilon_(epsilon), decay_(weight_decay),
        states_(parameters_.size()) {
    if (!std::isfinite(rate_) || rate_ <= 0 || !std::isfinite(beta1_) ||
        beta1_ < 0 || beta1_ >= 1 || !std::isfinite(beta2_) || beta2_ < 0 ||
        beta2_ >= 1 || !std::isfinite(epsilon_) || epsilon_ <= 0 ||
        !std::isfinite(decay_) || decay_ < 0)
      throw std::invalid_argument("invalid Adam hyperparameters");
    validate_parameters(parameters_);
  }
  void step() {
    for (std::size_t i = 0; i < parameters_.size(); ++i) {
      auto &p = parameters_[i];
      if (!p.has_grad())
        continue;
      if (!states_[i])
        states_[i].emplace(p.shape());
      auto &state = *states_[i];
      if (state.step == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Adam step counter overflow");
      kernels::Cpu<T>::adam_step(p.mutable_buffer(), p.grad_buffer(),
                                 state.first, state.second, ++state.step, rate_,
                                 beta1_, beta2_, epsilon_, decay_);
    }
  }
  void zero_grad() const {
    for (const auto &p : parameters_)
      p.zero_grad();
  }

private:
  std::vector<Tensor<T>> parameters_;
  T rate_, beta1_, beta2_, epsilon_, decay_;
  std::vector<std::optional<State>> states_;
};
} // namespace kittenlearn::nn
