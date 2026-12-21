#include <kittenlearn/classical/logistic_regression.hpp>
#include <kittenlearn/detail/gradient_descent.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <kittenlearn/nn/sgd.hpp>
#include <kittenlearn/ops.hpp>
namespace kittenlearn::classical {
template <class T>
LinearRegression<T>::LinearRegression(T learning_rate, int iterations, T l2)
    : rate_(learning_rate), iterations_(iterations), l2_(l2) {
  detail::validate_descent(rate_, iterations_, l2_);
}
template <class T>
LinearRegression<T> &LinearRegression<T>::fit(Input X, Input y) {
  detail::validate_supervised(X, y);
  Tensor<T> input(X), target(y),
      coef(Shape{static_cast<std::size_t>(X.cols()),
                 static_cast<std::size_t>(y.cols())},
           true),
      bias(Shape{1, static_cast<std::size_t>(y.cols())}, true);
  nn::SGD<T> weights({coef}, rate_, T(0), l2_), intercept({bias}, rate_);
  for (int i = 0; i < iterations_; ++i) {
    weights.zero_grad();
    intercept.zero_grad();
    mse_loss(matmul(input, coef) + bias, target).backward();
    weights.step();
    intercept.step();
    if (!coef.all_finite() || !bias.all_finite())
      throw std::runtime_error(
          "gradient descent diverged; reduce learning_rate");
  }
  set_state({coef.eigen(), bias.eigen()});
  return *this;
}
template <class T> MatRM<T> LinearRegression<T>::predict(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.coef.rows());
  return (X * s.coef).rowwise() + s.intercept.row(0);
}
template <class T>
const typename LinearRegression<T>::State &LinearRegression<T>::state() const {
  if (!state_)
    throw std::logic_error("LinearRegression must be fitted");
  return *state_;
}
template <class T> void LinearRegression<T>::set_state(State s) {
  detail::validate_features(s.coef);
  detail::validate_features(s.intercept);
  if (s.intercept.rows() != 1 || s.intercept.cols() != s.coef.cols())
    throw std::invalid_argument("invalid linear regression state");
  state_ = std::move(s);
}

template <class T>
LogisticRegression<T>::LogisticRegression(T learning_rate, int iterations, T l2)
    : rate_(learning_rate), iterations_(iterations), l2_(l2) {
  detail::validate_descent(rate_, iterations_, l2_);
}
template <class T>
LogisticRegression<T> &
LogisticRegression<T>::fit(Input X, const Eigen::Ref<const Labels> &y,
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
  nn::SGD<T> weights({coef}, rate_, T(0), l2_), intercept({bias}, rate_);
  Tensor<T> targets(
      kernels::Cpu<T>::class_targets(y, static_cast<std::size_t>(n_classes)));
  for (int i = 0; i < iterations_; ++i) {
    weights.zero_grad();
    intercept.zero_grad();
    cross_entropy(matmul(input, coef) + bias, targets).backward();
    weights.step();
    intercept.step();
    if (!coef.all_finite() || !bias.all_finite())
      throw std::runtime_error(
          "gradient descent diverged; reduce learning_rate");
  }
  set_state({coef.eigen(), bias.eigen(), n_classes});
  return *this;
}
template <class T>
MatRM<T> LogisticRegression<T>::predict_proba(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.coef.rows());
  MatRM<T> logits = (X * s.coef).rowwise() + s.intercept.row(0);
  NoGradGuard guard;
  return softmax(Tensor<T>(logits)).eigen();
}
template <class T> Labels LogisticRegression<T>::predict(Input X) const {
  auto p = predict_proba(X);
  Labels result(X.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    Eigen::Index label;
    p.row(i).maxCoeff(&label);
    result(i) = static_cast<std::int32_t>(label);
  }
  return result;
}
template <class T>
const typename LogisticRegression<T>::State &
LogisticRegression<T>::state() const {
  if (!state_)
    throw std::logic_error("LogisticRegression must be fitted");
  return *state_;
}
template <class T> void LogisticRegression<T>::set_state(State s) {
  detail::validate_features(s.coef);
  detail::validate_features(s.intercept);
  if (s.n_classes < 2 || s.coef.cols() != s.n_classes ||
      s.intercept.rows() != 1 || s.intercept.cols() != s.n_classes)
    throw std::invalid_argument("invalid logistic regression state");
  state_ = std::move(s);
}

template class LinearRegression<float>;
template class LinearRegression<double>;
template class LogisticRegression<float>;
template class LogisticRegression<double>;
} // namespace kittenlearn::classical
