#pragma once
#include <kittenlearn/classical/linear_regression.hpp>
namespace kittenlearn::classical {
template <class T = float> class LogisticRegression {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> coef, intercept;
    int n_classes = 0;
  };
  // l2 adds l2 / 2 * ||coef||^2 to the loss; the intercept is not penalised.
  explicit LogisticRegression(T learning_rate = T(0.1), int iterations = 1000,
                              T l2 = T(0));
  LogisticRegression &fit(Input X, const Eigen::Ref<const Labels> &y,
                          int n_classes);
  MatRM<T> predict_proba(Input X) const;
  Labels predict(Input X) const;
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const;
  void set_state(State s);

private:
  T rate_;
  int iterations_;
  T l2_;
  std::optional<State> state_;
};
extern template class LogisticRegression<float>;
extern template class LogisticRegression<double>;
} // namespace kittenlearn::classical
