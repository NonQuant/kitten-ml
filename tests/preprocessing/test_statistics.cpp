#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kittenlearn/preprocessing/statistics.hpp>
#include <limits>
#include <stdexcept>

namespace {
using Stats = kittenlearn::preprocessing::ColumnStatistics<float>;
using Catch::Approx;
constexpr float missing = std::numeric_limits<float>::quiet_NaN();

kittenlearn::MatRM<float> with_missing() {
  kittenlearn::MatRM<float> X(4, 3);
  X << 1, missing, missing, //
      2, 4, missing,        //
      missing, 4, missing,  //
      6, 1, missing;
  return X;
}
} // namespace

TEST_CASE("Column statistics skip missing values", "[preprocessing][stats]") {
  const auto X = with_missing();
  REQUIRE(Stats::mean(X)(0) == Approx(3.0));
  REQUIRE(Stats::mean(X)(1) == Approx(3.0));
  REQUIRE(Stats::std(X)(0) == Approx(std::sqrt(14.0 / 3.0)));
  REQUIRE(Stats::std(X)(1) == Approx(std::sqrt(2.0)));
  REQUIRE(Stats::min(X)(0) == 1.0);
  REQUIRE(Stats::max(X)(0) == 6.0);
  REQUIRE(Stats::median(X)(0) == 2.0);
  REQUIRE(Stats::median(X)(1) == 4.0);
  REQUIRE(Stats::most_frequent(X)(1) == 4.0);
}

TEST_CASE("Column statistics of an all-missing column are NaN",
          "[preprocessing][stats]") {
  const auto X = with_missing();
  for (const auto &values :
       {Stats::mean(X), Stats::std(X), Stats::min(X), Stats::max(X),
        Stats::median(X), Stats::most_frequent(X)})
    REQUIRE(std::isnan(values(2)));
}

TEST_CASE("Median of an even count averages the middle pair",
          "[preprocessing][stats]") {
  kittenlearn::MatRM<double> X(4, 1);
  X << 7, 1, 3, 10;
  REQUIRE(kittenlearn::preprocessing::ColumnStatistics<double>::median(X)(0) ==
          5.0);
}

TEST_CASE("Most frequent value breaks ties toward the smallest",
          "[preprocessing][stats]") {
  kittenlearn::MatRM<float> X(5, 1);
  X << 3, 2, 3, 2, 9;
  REQUIRE(Stats::most_frequent(X)(0) == 2.0);
}

TEST_CASE("Population standard deviation of a constant column is zero",
          "[preprocessing][stats]") {
  kittenlearn::MatRM<float> X = kittenlearn::MatRM<float>::Constant(3, 1, 4);
  REQUIRE(Stats::std(X)(0) == 0.0);
}

TEST_CASE("Mean accumulates float input in double", "[preprocessing][stats]") {
  kittenlearn::MatRM<float> X =
      kittenlearn::MatRM<float>::Constant(1000000, 1, 0.1F);
  REQUIRE(Stats::mean(X)(0) ==
          Approx(static_cast<double>(0.1F)).epsilon(1e-12));
}

TEST_CASE("scale_columns shifts and divides each column keeping NaN",
          "[preprocessing][stats]") {
  kittenlearn::MatRM<float> X(2, 2);
  X << 1, missing, 3, 8;
  Eigen::RowVectorXd shift(2), scale(2);
  shift << 1, 2;
  scale << 2, 3;
  const auto result = Stats::scale_columns(X, shift, scale);
  REQUIRE(result(0, 0) == 0.0F);
  REQUIRE(result(1, 0) == 1.0F);
  REQUIRE(std::isnan(result(0, 1)));
  REQUIRE(result(1, 1) == 2.0F);
  REQUIRE_THROWS_AS(Stats::scale_columns(X, shift.head(1), scale),
                    std::invalid_argument);
}

TEST_CASE("fill_nan replaces only missing values", "[preprocessing][stats]") {
  const auto X = with_missing();
  Eigen::RowVectorXd values(3);
  values << -1, -2, -3;
  const auto filled = Stats::fill_nan(X, values);
  REQUIRE(filled(0, 0) == 1.0F);
  REQUIRE(filled(2, 0) == -1.0F);
  REQUIRE(filled(0, 1) == -2.0F);
  REQUIRE((filled.col(2).array() == -3.0F).all());
  REQUIRE_THROWS_AS(Stats::fill_nan(X, values.head(2)), std::invalid_argument);
}
