#pragma once
#include <kittenlearn/detail/gradient_descent.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <kittenlearn/nn/sgd.hpp>
#include <kittenlearn/ops.hpp>
namespace kittenlearn::classical {
template <class T = float> class LinearRegression {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> coef, intercept;
  };
  explicit LinearRegression(T learning_rate = T(0.01), int iterations = 1000)
      : rate_(learning_rate), iterations_(iterations) {
    detail::validate_descent(rate_, iterations_);
  }
  LinearRegression &fit(Input X, Input y) {
    detail::validate_supervised(X, y);
    Tensor<T> input(X), target(y),
        coef(Shape{static_cast<std::size_t>(X.cols()),
                   static_cast<std::size_t>(y.cols())},
             true),
        bias(Shape{1, static_cast<std::size_t>(y.cols())}, true);
    nn::SGD<T> optimizer({coef, bias}, rate_);
    for (int i = 0; i < iterations_; ++i) {
      optimizer.zero_grad();
      mse_loss(matmul(input, coef) + bias, target).backward();
      optimizer.step();
      if (!coef.all_finite() || !bias.all_finite())
        throw std::runtime_error(
            "gradient descent diverged; reduce learning_rate");
    }
    set_state({coef.eigen(), bias.eigen()});
    return *this;
  }
  MatRM<T> predict(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.coef.rows());
    return (X * s.coef).rowwise() + s.intercept.row(0);
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const {
    if (!state_)
      throw std::logic_error("LinearRegression must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_features(s.coef);
    detail::validate_features(s.intercept);
    if (s.intercept.rows() != 1 || s.intercept.cols() != s.coef.cols())
      throw std::invalid_argument("invalid linear regression state");
    state_ = std::move(s);
  }

private:
  T rate_;
  int iterations_;
  std::optional<State> state_;
};
extern template class LinearRegression<float>;
extern template class LinearRegression<double>;
} // namespace kittenlearn::classical
