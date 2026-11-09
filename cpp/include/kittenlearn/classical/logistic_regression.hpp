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
  explicit LogisticRegression(T learning_rate = T(0.1), int iterations = 1000)
      : rate_(learning_rate), iterations_(iterations) {
    detail::validate_descent(rate_, iterations_);
  }
  LogisticRegression &fit(Input X, const Eigen::Ref<const Labels> &y,
                          int n_classes) {
    detail::validate_features(X);
    detail::validate_labels(X.rows(), y, n_classes);
    if (n_classes < 2)
      throw std::invalid_argument(
          "LogisticRegression requires at least two classes");
    Tensor<T> input(X),
        coef(Shape{static_cast<std::size_t>(X.cols()),
                   static_cast<std::size_t>(n_classes)},
             true),
        bias(Shape{1, static_cast<std::size_t>(n_classes)}, true);
    nn::SGD<T> optimizer({coef, bias}, rate_);
    Tensor<T> targets(
        kernels::Cpu<T>::class_targets(y, static_cast<std::size_t>(n_classes)));
    for (int i = 0; i < iterations_; ++i) {
      optimizer.zero_grad();
      cross_entropy(matmul(input, coef) + bias, targets).backward();
      optimizer.step();
      if (!coef.all_finite() || !bias.all_finite())
        throw std::runtime_error(
            "gradient descent diverged; reduce learning_rate");
    }
    set_state({coef.eigen(), bias.eigen(), n_classes});
    return *this;
  }
  MatRM<T> predict_proba(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.coef.rows());
    MatRM<T> logits = (X * s.coef).rowwise() + s.intercept.row(0);
    NoGradGuard guard;
    return softmax(Tensor<T>(logits)).eigen();
  }
  Labels predict(Input X) const {
    auto p = predict_proba(X);
    Labels result(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
      Eigen::Index label;
      p.row(i).maxCoeff(&label);
      result(i) = static_cast<std::int32_t>(label);
    }
    return result;
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const {
    if (!state_)
      throw std::logic_error("LogisticRegression must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_features(s.coef);
    detail::validate_features(s.intercept);
    if (s.n_classes < 2 || s.coef.cols() != s.n_classes ||
        s.intercept.rows() != 1 || s.intercept.cols() != s.n_classes)
      throw std::invalid_argument("invalid logistic regression state");
    state_ = std::move(s);
  }

private:
  T rate_;
  int iterations_;
  std::optional<State> state_;
};
extern template class LogisticRegression<float>;
extern template class LogisticRegression<double>;
} // namespace kittenlearn::classical
