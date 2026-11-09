#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/classical/knn.hpp>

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
