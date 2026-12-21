#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kittenlearn/classical/knn.hpp>
#include <kittenlearn/detail/distance.hpp>
#include <limits>

TEST_CASE("k-NN predicts by majority vote", "[classical][knn]") {
  kittenlearn::MatRM<double> X(6, 2);
  X << 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 5.0, 5.0, 5.0, 6.0, 6.0, 5.0;
  Eigen::VectorXi y(6);
  y << 0, 0, 0, 1, 1, 1;
  kittenlearn::MatRM<double> queries(2, 2);
  queries << 0.25, 0.25, 5.25, 5.25;

  kittenlearn::classical::KNNClassifier<double> model(3);
  Eigen::VectorXi expected(2);
  expected << 0, 1;
  REQUIRE(model.fit(X, y, 2).predict(queries) == expected);
}

TEST_CASE("k-NN resolves vote ties using the smallest label",
          "[classical][knn]") {
  kittenlearn::MatRM<double> X(2, 1);
  X << -1.0, 1.0;
  Eigen::VectorXi y(2);
  y << 1, 0;
  kittenlearn::MatRM<double> query(1, 1);
  query << 0.0;

  REQUIRE(kittenlearn::classical::KNNClassifier<double>(2).fit(X, y, 2).predict(
              query)(0) == 0);
}

TEST_CASE("k-NN validates fitting and feature dimensions", "[classical][knn]") {
  kittenlearn::classical::KNNClassifier<double> model(1);
  REQUIRE_THROWS_AS(model.predict(kittenlearn::MatRM<double>::Ones(1, 1)),
                    std::logic_error);

  kittenlearn::MatRM<double> X = kittenlearn::MatRM<double>::Ones(2, 2);
  Eigen::VectorXi y(2);
  y << 0, 1;
  model.fit(X, y, 2);
  REQUIRE_THROWS_AS(model.predict(kittenlearn::MatRM<double>::Ones(1, 3)),
                    std::invalid_argument);
}
TEST_CASE("Neighbor distances skip missing coordinates and rescale",
          "[knn][nan]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  kittenlearn::MatRM<double> X(3, 3), Y(2, 3);
  X << 0, 0, 0, 1, nan, 3, nan, nan, nan;
  Y << 1, 2, 2, nan, 4, nan;
  const auto distances =
      kittenlearn::detail::nan_squared_euclidean_distances(X, Y);
  REQUIRE(distances(0, 0) == 9);
  // Only the first and last coordinates are shared: (0 + 1) * 3 / 2.
  REQUIRE(distances(1, 0) == 1.5);
  // The middle coordinate is the only candidate and it is missing in row 1.
  REQUIRE(std::isinf(distances(1, 1)));
  REQUIRE(std::isinf(distances(2, 0)));
  REQUIRE(distances(0, 1) == 48);
  REQUIRE(kittenlearn::detail::nan_squared_euclidean_distances(X.topRows(1),
                                                               Y.topRows(1)) ==
          kittenlearn::detail::squared_euclidean_distances(X.topRows(1),
                                                           Y.topRows(1)));
}
TEST_CASE("Neighbor models train and predict with missing values",
          "[knn][nan]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  kittenlearn::MatRM<double> X(4, 2), y(4, 1), query(2, 2);
  X << 0, nan, 0, 1, 10, 10, 11, nan;
  y << 1, 1, 5, 5;
  query << 0, nan, 9, nan;
  kittenlearn::Labels labels(4);
  labels << 0, 0, 1, 1;
  kittenlearn::classical::KNNClassifier<double> classifier(1);
  kittenlearn::Labels expected(2);
  expected << 0, 1;
  REQUIRE(classifier.fit(X, labels, 2).predict(query) == expected);
  kittenlearn::classical::KNNRegressor<double> regressor(2);
  kittenlearn::MatRM<double> means(2, 1);
  means << 1, 5;
  REQUIRE(regressor.fit(X, y).predict(query) == means);
  X(0, 0) = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(regressor.fit(X, y), std::invalid_argument);
}
