#include <Eigen/QR>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/datasets/generators.hpp>
#include <stdexcept>

namespace kd = kittenlearn::datasets;

namespace {
Eigen::Index count_label(const Eigen::VectorXd &y, double label) {
  return (y.array() == label).count();
}
} // namespace

TEST_CASE("make_blobs returns balanced reproducible clusters",
          "[datasets][generators]") {
  const auto first = kd::make_blobs(30, 3, 4, 0.5, 42);
  const auto second = kd::make_blobs(30, 3, 4, 0.5, 42);
  REQUIRE(first.X.rows() == 30);
  REQUIRE(first.X.cols() == 4);
  REQUIRE(first.X == second.X);
  REQUIRE(first.y == second.y);
  for (double label : {0.0, 1.0, 2.0})
    REQUIRE(count_label(first.y, label) == 10);
  REQUIRE(first.X != kd::make_blobs(30, 3, 4, 0.5, 43).X);
}

TEST_CASE("make_blobs keeps rows of a class near one centre",
          "[datasets][generators]") {
  const auto data = kd::make_blobs(40, 2, 2, 0.0, 1);
  for (Eigen::Index row = 1; row < data.X.rows(); ++row)
    if (data.y(row) == data.y(0))
      REQUIRE(data.X.row(row) == data.X.row(0));
}

TEST_CASE("make_moons draws two half circles", "[datasets][generators]") {
  const auto data = kd::make_moons(101, 0.0, 3);
  REQUIRE(data.X.rows() == 101);
  REQUIRE(count_label(data.y, 0.0) == 50);
  REQUIRE(count_label(data.y, 1.0) == 51);
  for (Eigen::Index row = 0; row < data.X.rows(); ++row) {
    const double x = data.X(row, 0), y = data.X(row, 1);
    if (data.y(row) == 0.0)
      REQUIRE(x * x + y * y == Catch::Approx(1.0));
    else
      REQUIRE((x - 1) * (x - 1) + (y - 0.5) * (y - 0.5) == Catch::Approx(1.0));
  }
  REQUIRE(data.X == kd::make_moons(101, 0.0, 3).X);
}

TEST_CASE("make_xor labels each corner with x0 xor x1",
          "[datasets][generators]") {
  const auto data = kd::make_xor(8, 0.0, 0);
  for (Eigen::Index row = 0; row < data.X.rows(); ++row) {
    const bool a = data.X(row, 0) == 1.0, b = data.X(row, 1) == 1.0;
    REQUIRE(data.y(row) == static_cast<double>(a != b));
  }
  REQUIRE(count_label(data.y, 1.0) == 4);
  const auto noisy = kd::make_xor(8, 0.1, 0);
  REQUIRE(noisy.X != data.X);
  REQUIRE(noisy.y == data.y);
}

TEST_CASE("make_regression is linear without noise", "[datasets][generators]") {
  const auto data = kd::make_regression(50, 3, 0.0, 9);
  const Eigen::VectorXd coefficients =
      data.X.colPivHouseholderQr().solve(data.y);
  REQUIRE((data.X * coefficients - data.y).norm() < 1e-9);
  REQUIRE(kd::make_regression(50, 3, 0.5, 9).y != data.y);
  REQUIRE(kd::make_regression(50, 3, 0.5, 9).X == data.X);
}

TEST_CASE("Generators validate their arguments", "[datasets][generators]") {
  REQUIRE_THROWS_AS(kd::make_blobs(0, 2, 2, 1.0, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_blobs(10, 0, 2, 1.0, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_blobs(10, 2, 0, 1.0, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_blobs(10, 2, 2, -1.0, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_moons(10, -0.1, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_xor(-1, 0.0, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(kd::make_regression(10, 0, 0.0, 0), std::invalid_argument);
}
