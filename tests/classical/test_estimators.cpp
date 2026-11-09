#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/classical.hpp>
#include <limits>

TEST_CASE("Decision tree learns recursive splits with encoded labels",
          "[tree]") {
  kittenlearn::MatRM<double> X(6, 1);
  X << 0, 1, 2, 3, 4, 5;
  Eigen::VectorXi y(6);
  y << 0, 0, 1, 1, 0, 0;
  kittenlearn::classical::DecisionTreeClassifier<double> tree;
  REQUIRE_THROWS_AS(tree.predict(X), std::logic_error);
  REQUIRE(tree.fit(X, y, 2).predict(X) == y);
  kittenlearn::classical::DecisionTreeClassifier<double> stump(0);
  REQUIRE((stump.fit(X, y, 2).predict(X).array() == 0).all());
  X.setOnes();
  REQUIRE((tree.fit(X, y, 2).predict(X).array() == 0).all());
  REQUIRE_THROWS_AS(tree.predict(kittenlearn::MatRM<double>::Ones(1, 2)),
                    std::invalid_argument);
}

TEST_CASE("Linear regression learns slopes and intercepts with autograd",
          "[regression]") {
  kittenlearn::MatRM<double> X(5, 1);
  X << -2, -1, 0, 1, 2;
  kittenlearn::MatRM<double> y(5, 2);
  y.col(0) = (2 * X.array() + 3).matrix();
  y.col(1) = (-X.array() - 2).matrix();
  kittenlearn::classical::LinearRegression<double> model(0.1, 500);
  REQUIRE_THROWS_AS(model.predict(X), std::logic_error);
  REQUIRE(model.fit(X, y).predict(X).isApprox(y, 1e-7));
  kittenlearn::MatRM<double> query(2, 1), expected(2, 2);
  query << -3, 3;
  expected << -3, 1, 9, -5;
  REQUIRE(model.predict(query).isApprox(expected, 1e-7));
  REQUIRE(model.fit(X, y).predict(X).isApprox(y, 1e-7));
}

TEST_CASE("Logistic regression learns binary and multinomial distributions",
          "[logistic]") {
  kittenlearn::MatRM<double> X(6, 2);
  X << -3, 0, -2, 0, 3, 0, 2, 0, 0, 3, 0, 2;
  kittenlearn::Labels y(6);
  y << 0, 0, 1, 1, 2, 2;
  kittenlearn::classical::LogisticRegression<double> model;
  REQUIRE_THROWS_AS(model.predict(X), std::logic_error);
  REQUIRE(model.fit(X, y, 3).predict(X) == y);
  const auto p = model.predict_proba(X);
  REQUIRE(p.cols() == 3);
  REQUIRE(p.allFinite());
  REQUIRE((p.array() >= 0).all());
  REQUIRE((p.array() <= 1).all());
  REQUIRE(p.rowwise().sum().isApprox(kittenlearn::MatRM<double>::Ones(6, 1),
                                     1e-12));
  kittenlearn::MatRM<double> extreme(2, 2);
  extreme << -10000, 0, 10000, 0;
  REQUIRE(model.predict_proba(extreme).allFinite());
  y << 0, 0, 1, 1, 0, 0;
  REQUIRE(model.fit(X, y, 2).predict(X) == y);
  REQUIRE(model.predict_proba(X).cols() == 2);
}
TEST_CASE("Gradient estimators reject invalid inputs",
          "[regression][logistic]") {
  using namespace kittenlearn;
  REQUIRE_THROWS_AS(classical::LinearRegression<double>(0),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(classical::LogisticRegression<double>(0.1, 0),
                    std::invalid_argument);
  MatRM<double> X = MatRM<double>::Ones(3, 1),
                targets = MatRM<double>::Zero(3, 1);
  Labels y(3);
  y << 0, 1, 0;
  classical::LogisticRegression<double> logistic;
  REQUIRE_THROWS_AS(logistic.fit(X, y, 1), std::invalid_argument);
  y(0) = -1;
  REQUIRE_THROWS_AS(logistic.fit(X, y, 2), std::invalid_argument);
  y(0) = 2;
  REQUIRE_THROWS_AS(logistic.fit(X, y, 2), std::invalid_argument);
  X(0, 0) = std::numeric_limits<double>::quiet_NaN();
  classical::LinearRegression<double> linear;
  REQUIRE_THROWS_AS(linear.fit(X, targets), std::invalid_argument);
}
