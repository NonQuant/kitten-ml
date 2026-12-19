#pragma once
#include <kittenlearn/core/types.hpp>
#include <optional>
namespace kittenlearn::classical {
template <class T = float> class LinearRegression {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> coef, intercept;
  };
  explicit LinearRegression(T learning_rate = T(0.01), int iterations = 1000);
  LinearRegression &fit(Input X, Input y);
  MatRM<T> predict(Input X) const;
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const;
  void set_state(State s);

private:
  T rate_;
  int iterations_;
  std::optional<State> state_;
};
extern template class LinearRegression<float>;
extern template class LinearRegression<double>;
} // namespace kittenlearn::classical
