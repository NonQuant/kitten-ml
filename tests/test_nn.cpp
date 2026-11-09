#include <Eigen/Dense>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/nn.hpp>

using namespace kittenlearn;

TEST_CASE("Linear forward and backward", "[nn]") {
  nn::Linear<double> layer(3, 2);
  layer.W.eigen() << 1.0, -1.0, 2.0, 0.5, -0.5, 3.0;
  layer.b.eigen() << 0.25, -0.75;

  Eigen::MatrixXd x_data(2, 3);
  x_data << 1.0, 2.0, -1.0, 0.5, -2.0, 3.0;
  auto x = Tensor<double>(x_data, true);
  auto out = layer.forward(x);

  Eigen::MatrixXd expected(2, 2);
  expected << 5.75, -3.75, -4.75, 6.75;
  REQUIRE(out.eigen().isApprox(expected));

  out.backward();

  Eigen::MatrixXd expected_x_grad(2, 3);
  expected_x_grad << 0.0, 2.5, 2.5, 0.0, 2.5, 2.5;
  Eigen::MatrixXd expected_W_grad(3, 2);
  expected_W_grad << 1.5, 1.5, 0.0, 0.0, 2.0, 2.0;

  REQUIRE(x.grad().isApprox(expected_x_grad));
  REQUIRE(layer.W.grad().isApprox(expected_W_grad));
  REQUIRE(layer.b.grad().isApprox(Eigen::MatrixXd::Constant(1, 2, 2.0)));
}

TEST_CASE("MSELoss computes the mean loss and gradients", "[nn][loss]") {
  Eigen::MatrixXd prediction_data(2, 2);
  prediction_data << 1.0, 2.0, 3.0, 5.0;
  Eigen::MatrixXd target_data(2, 2);
  target_data << 0.0, 2.0, 1.0, 4.0;
  auto prediction = Tensor<double>(prediction_data, true);
  auto target = Tensor<double>(target_data, true);

  auto loss = nn::MSELoss<double>().forward(prediction, target);
  REQUIRE(loss.eigen()(0, 0) == Catch::Approx(1.5));

  loss.backward();
  Eigen::MatrixXd expected_gradient(2, 2);
  expected_gradient << 0.5, 0.0, 1.0, 0.5;
  REQUIRE(prediction.grad().isApprox(expected_gradient));
  REQUIRE(target.grad().isApprox(-expected_gradient));
}

TEST_CASE("CrossEntropyLoss is stable and differentiates logits",
          "[nn][loss]") {
  Eigen::MatrixXd logits_data(2, 3);
  logits_data << 1000.0, 1001.0, 999.0, -1000.0, -998.0, -999.0;
  Eigen::MatrixXd target_data(2, 3);
  target_data << 0.0, 1.0, 0.0, 1.0, 0.0, 0.0;
  auto logits = Tensor<double>(logits_data, true);
  auto target = Tensor<double>(target_data, true);

  auto loss = nn::CrossEntropyLoss<double>()(logits, target);
  REQUIRE(loss.eigen()(0, 0) == Catch::Approx(1.4076059644));
  REQUIRE(std::isfinite(loss.eigen()(0, 0)));

  loss.backward();
  Eigen::MatrixXd probabilities(2, 3);
  probabilities << 0.2447284711, 0.6652409558, 0.0900305732, 0.0900305732,
      0.6652409558, 0.2447284711;
  REQUIRE(logits.grad().isApprox((probabilities - target_data) / 2.0, 1e-9));
}

TEST_CASE("CrossEntropyLoss accepts class-index targets", "[nn][loss]") {
  Eigen::MatrixXd logits_data(2, 3);
  logits_data << 1.0, 2.0, 3.0, 3.0, 1.0, -1.0;
  Labels labels_data(2);
  labels_data << 2.0, 0.0;
  auto logits = Tensor<double>(logits_data, true);
  auto labels = labels_data;

  auto loss = nn::CrossEntropyLoss<double>().forward(logits, labels);
  REQUIRE(loss.eigen()(0, 0) == Catch::Approx(0.2752685978));
  loss.backward();
  REQUIRE(logits.grad().rowwise().sum().isZero(1e-12));
}

TEST_CASE("SGD updates parameters and clears their gradients",
          "[nn][optimizer]") {
  auto first =
      Tensor<double>((Eigen::MatrixXd(1, 2) << 1.0, -2.0).finished(), true);
  auto second =
      Tensor<double>((Eigen::MatrixXd(2, 1) << 3.0, 4.0).finished(), true);
  first.grad_eigen() << 0.5, -1.0;
  second.grad_eigen() << 2.0, -0.5;

  nn::SGD<double> optimizer({first, second}, 0.1);
  optimizer.step();
  optimizer.zero_grad();

  Eigen::MatrixXd expected_first(1, 2);
  expected_first << 0.95, -1.9;
  Eigen::MatrixXd expected_second(2, 1);
  expected_second << 2.8, 4.05;
  REQUIRE(first.eigen().isApprox(expected_first));
  REQUIRE(second.eigen().isApprox(expected_second));
  REQUIRE_FALSE(first.has_grad());
  REQUIRE_FALSE(second.has_grad());
}

TEST_CASE("SGD can clear gradients without taking a step", "[nn][optimizer]") {
  auto parameter = Tensor<double>(Eigen::MatrixXd::Constant(2, 2, 1.0), true);
  parameter.grad_eigen().setConstant(3.0);
  nn::SGD<double> optimizer({parameter}, 0.01);

  optimizer.zero_grad();

  REQUIRE(parameter.eigen().isApprox(Eigen::MatrixXd::Constant(2, 2, 1.0)));
  REQUIRE_FALSE(parameter.has_grad());
}
