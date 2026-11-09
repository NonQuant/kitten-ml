#pragma once
#include <cmath>
#include <kittenlearn/nn/loss.hpp>
#include <kittenlearn/nn/sgd.hpp>
namespace kittenlearn::detail {
inline void validate_descent(double rate, int iterations) {
  if (!std::isfinite(rate) || rate <= 0 || iterations <= 0)
    throw std::invalid_argument(
        "learning_rate and iterations must be positive");
}
inline Eigen::MatrixXd train_linear_model(const Eigen::MatrixXd &X,
                                          const Eigen::MatrixXd &y, double rate,
                                          int iterations, bool logistic) {
  Eigen::MatrixXd design(X.rows(), X.cols() + 1);
  design.leftCols(X.cols()) = X;
  design.col(X.cols()).setOnes();
  Tensor<double> weights(Shape{static_cast<std::size_t>(design.cols()),
                               static_cast<std::size_t>(y.cols())},
                         true);
  Tensor<double> input(design), target(y);
  nn::SGD<double> optimizer({weights}, rate);
  for (int epoch = 0; epoch < iterations; ++epoch) {
    optimizer.zero_grad();
    auto logits = matmul(input, weights);
    auto loss =
        logistic ? bce_with_logits(logits, target) : mse_loss(logits, target);
    loss.backward();
    optimizer.step();
    if (!weights.all_finite())
      throw std::runtime_error(
          "gradient descent diverged; reduce learning_rate");
  }
  return weights.eigen();
}
} // namespace kittenlearn::detail
