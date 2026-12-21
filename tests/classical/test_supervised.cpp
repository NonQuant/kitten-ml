#include <Eigen/Cholesky>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kittenlearn/classical.hpp>
#include <limits>
using namespace kittenlearn;

TEST_CASE("Classifiers return normalized vote and leaf probabilities",
          "[classical]") {
  MatRM<double> X(4, 1);
  X << 0, 1, 2, 3;
  Labels y(4);
  y << 0, 0, 1, 2;
  classical::KNNClassifier<double> knn(4);
  knn.fit(X, y, 3);
  MatRM<double> query(1, 1);
  query << 1;
  MatRM<double> expected(1, 3);
  expected << 0.5, 0.25, 0.25;
  REQUIRE(knn.predict_proba(query).isApprox(expected, 1e-12));
  classical::DecisionTreeClassifier<double> stump(0);
  stump.fit(X, y, 3);
  REQUIRE(stump.predict_proba(query).isApprox(expected, 1e-12));
  REQUIRE(stump.predict(query)(0) == 0);
  y(0) = 3;
  REQUIRE_THROWS_AS(knn.fit(X, y, 3), std::invalid_argument);
  y(0) = -1;
  REQUIRE_THROWS_AS(stump.fit(X, y, 3), std::invalid_argument);
}
TEST_CASE("Regressors learn multioutput means and recursive variance splits",
          "[classical]") {
  MatRM<double> X(6, 1), y(6, 2);
  X << 0, 1, 2, 3, 4, 5;
  y << 1e12, 0, 1e12, 0, 1e12 + 1, 10, 1e12 + 1, 10, 1e12 + 2, 20, 1e12 + 2, 20;
  classical::DecisionTreeRegressor<double> tree;
  REQUIRE_THROWS_AS(tree.predict(X), std::logic_error);
  REQUIRE(tree.fit(X, y).predict(X) == y);
  classical::KNNRegressor<double> knn(2);
  knn.fit(X, y);
  MatRM<double> query(1, 1);
  query << 2.5;
  REQUIRE(knn.predict(query)(0, 1) == Catch::Approx(10));
  REQUIRE_THROWS_AS(knn.predict(MatRM<double>::Zero(2, 3)),
                    std::invalid_argument);
}
TEST_CASE("Fitted supervised state round trips without retraining", "[state]") {
  MatRM<double> X(4, 1), y(4, 1);
  X << -2, -1, 1, 2;
  y << -3, -1, 3, 5;
  Labels labels(4);
  labels << 0, 0, 1, 1;
  classical::LinearRegression<double> linear(0.1, 200), linear_copy;
  linear.fit(X, y);
  linear_copy.set_state(linear.state());
  REQUIRE(linear_copy.predict(X) == linear.predict(X));
  classical::LogisticRegression<double> logistic, logistic_copy;
  logistic.fit(X, labels, 2);
  logistic_copy.set_state(logistic.state());
  REQUIRE(logistic_copy.predict_proba(X) == logistic.predict_proba(X));
  classical::KNNClassifier<double> knn(2), knn_copy(2);
  knn.fit(X, labels, 2);
  knn_copy.set_state(knn.state());
  REQUIRE(knn_copy.predict(X) == knn.predict(X));
  classical::KNNRegressor<double> reg(2), reg_copy(2);
  reg.fit(X, y);
  reg_copy.set_state(reg.state());
  REQUIRE(reg_copy.predict(X) == reg.predict(X));
  classical::DecisionTreeClassifier<double> tree, tree_copy;
  tree.fit(X, labels, 2);
  tree_copy.set_state(tree.state());
  REQUIRE(tree_copy.predict(X) == tree.predict(X));
  classical::DecisionTreeRegressor<double> tr, tr_copy;
  tr.fit(X, y);
  tr_copy.set_state(tr.state());
  REQUIRE(tr_copy.predict(X) == tr.predict(X));
  auto bad = tree.state();
  bad.nodes[0].left = 0;
  REQUIRE_THROWS_AS(tree_copy.set_state(bad), std::invalid_argument);
  REQUIRE(tree_copy.predict(X) ==
          tree.predict(X)); // Invalid state does not replace a fitted model.
}
TEST_CASE("Float32 models accept row major zero copy maps",
          "[classical][float32]") {
  float raw[] = {-2, -1, 1, 2};
  Eigen::Map<const MatRM<float>> X(raw, 4, 1);
  Labels y(4);
  y << 0, 0, 1, 1;
  MatRM<float> target(4, 1);
  target << -3, -1, 3, 5;
  classical::LinearRegression<> linear(0.1f, 300);
  REQUIRE(linear.fit(X, target).predict(X).isApprox(target, 1e-4f));
  classical::LogisticRegression<> logistic;
  REQUIRE(logistic.fit(X, y, 2).predict(X) == y);
  classical::KNNClassifier<> knn(1);
  REQUIRE(knn.fit(X, y, 2).predict(X) == y);
  classical::KNNRegressor<> reg(1);
  REQUIRE(reg.fit(X, target).predict(X) == target);
  classical::DecisionTreeClassifier<> tree;
  REQUIRE(tree.fit(X, y, 2).predict(X) == y);
  classical::DecisionTreeRegressor<> tr;
  REQUIRE(tr.fit(X, target).predict(X) == target);
}
TEST_CASE("Neighbor distance ties preserve training sample order", "[knn]") {
  MatRM<float> X(2, 1), query(1, 1), y(2, 1);
  X << -1, 1;
  query << 0;
  y << 3, 7;
  classical::KNNRegressor<> reg(1);
  REQUIRE(reg.fit(X, y).predict(query)(0, 0) == 3);
}

TEST_CASE("Neighbor distances retain differences on large offset data",
          "[knn][regression]") {
  MatRM<double> X(3, 1), y(3, 1), query(1, 1);
  X << 1e12, 1e12 + 1, 1e12 + 2;
  y << 0, 1, 2;
  query << 1e12 + 1.9;
  classical::KNNRegressor<double> reg(1);
  REQUIRE(reg.fit(X, y).predict(query)(0, 0) == 2);
}
TEST_CASE("Invalid fitted state and failed refits leave models unchanged",
          "[state]") {
  MatRM<double> X(3, 1);
  X << 0, 1, 2;
  Labels y(3);
  y << 0, 1, 1;
  classical::KNNClassifier<double> model(1);
  model.fit(X, y, 2);
  const auto before = model.predict(X);
  auto bad = model.state();
  bad.y(0) = 2;
  REQUIRE_THROWS_AS(model.set_state(bad), std::invalid_argument);
  REQUIRE(model.predict(X) == before);
  y(0) = -1;
  REQUIRE_THROWS_AS(model.fit(X, y, 2), std::invalid_argument);
  REQUIRE(model.predict(X) == before);
  classical::LinearRegression<double> linear;
  REQUIRE_THROWS_AS(
      linear.set_state({MatRM<double>::Ones(2, 2), MatRM<double>::Ones(1, 1)}),
      std::invalid_argument);
}
TEST_CASE("L2 penalty matches the ridge closed form and shrinks weights",
          "[classical][l2]") {
  MatRM<double> X(5, 2), y(5, 1);
  X << -2, 1, -1, -1, 0, 0.5, 1, -0.5, 2, 0;
  y << -3, -2, 0.5, 2, 3.5;
  const double l2 = 0.4;
  classical::LinearRegression<double> ridge(0.1, 5000, l2);
  ridge.fit(X, y);
  // The columns of X are centred, so the intercept is the mean of y and the
  // weights solve (X'X + n * l2 / 2 * I) w = X'y.
  const auto n = static_cast<double>(X.rows());
  MatRM<double> system = X.transpose() * X;
  system.diagonal().array() += n * l2 / 2;
  MatRM<double> expected = system.ldlt().solve(X.transpose() * y);
  REQUIRE(ridge.state().coef.isApprox(expected, 1e-6));
  REQUIRE(ridge.state().intercept(0, 0) == Catch::Approx(y.mean()));

  classical::LinearRegression<double> plain(0.1, 5000, 0);
  plain.fit(X, y);
  MatRM<double> least_squares =
      (X.transpose() * X).ldlt().solve(X.transpose() * y);
  REQUIRE(plain.state().coef.isApprox(least_squares, 1e-6));
  REQUIRE(ridge.state().coef.norm() < plain.state().coef.norm());
}
TEST_CASE("A larger L2 penalty shrinks logistic regression weights",
          "[classical][l2]") {
  MatRM<double> X(6, 1);
  X << -3, -2, -1, 1, 2, 3;
  Labels y(6);
  y << 0, 0, 1, 0, 1, 1;
  double previous = std::numeric_limits<double>::infinity();
  for (double l2 : {0.0, 0.1, 1.0}) {
    classical::LogisticRegression<double> model(0.1, 2000, l2);
    const double norm = model.fit(X, y, 2).state().coef.norm();
    REQUIRE(norm < previous);
    previous = norm;
  }
  classical::LogisticRegression<double> unpenalised(0.1, 2000, 0),
      fallback(0.1, 2000);
  REQUIRE(unpenalised.fit(X, y, 2).predict_proba(X) ==
          fallback.fit(X, y, 2).predict_proba(X));
  REQUIRE_THROWS_AS(classical::LogisticRegression<double>(0.1, 10, -1),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(classical::LinearRegression<double>(0.1, 10, NAN),
                    std::invalid_argument);
}
TEST_CASE("Trees skip missing values when scoring and route them by size",
          "[classical][nan]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  MatRM<double> X(7, 2);
  // Column 0 separates the classes wherever it is present; column 1 is noise.
  X << 0, 5, 1, nan, 2, 1, nan, 4, 10, 2, 11, 3, 12, 0;
  Labels y(7);
  y << 0, 0, 0, 0, 1, 1, 1;
  classical::DecisionTreeClassifier<double> tree(1);
  tree.fit(X, y, 2);
  const auto &root = tree.state().nodes[0];
  REQUIRE(root.feature == 0);
  REQUIRE(root.threshold == 6);
  // Three present rows went left and three right, so ties go left.
  REQUIRE(root.missing_left);
  MatRM<double> query(2, 2);
  query << nan, 0, 11, nan;
  Labels expected(2);
  expected << 0, 1;
  REQUIRE(tree.predict(query) == expected);

  X(0, 0) = nan;
  X(1, 0) = 1;
  tree.fit(X, y, 2);
  // Now two present rows go left and three right.
  REQUIRE_FALSE(tree.state().nodes[0].missing_left);
  REQUIRE(tree.predict(query)(0) == 1);

  X(2, 0) = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(tree.fit(X, y, 2), std::invalid_argument);
}
TEST_CASE("Trees fitted without missing values split as before",
          "[classical][nan]") {
  MatRM<double> X(6, 2), y(6, 1);
  X << 0, 3, 1, 2, 2, 1, 3, 0, 4, 5, 5, 4;
  y << 1, 1, 2, 2, 5, 5;
  classical::DecisionTreeRegressor<double> tree;
  REQUIRE(tree.fit(X, y).predict(X) == y);
  const auto &root = tree.state().nodes[0];
  REQUIRE(root.feature == 0);
  REQUIRE(root.threshold == 3.5);
  MatRM<double> nan_row(1, 2);
  nan_row << std::numeric_limits<double>::quiet_NaN(), 0;
  REQUIRE(std::isfinite(tree.predict(nan_row)(0, 0)));
}
TEST_CASE("Trees keep at least min_samples_leaf rows in every leaf",
          "[classical][tree]") {
  MatRM<double> X(6, 1), y(6, 1);
  X << 0, 1, 2, 3, 4, 5;
  y << 0, 10, 10, 10, 10, 10;
  classical::DecisionTreeRegressor<double> free_tree(1), leafy(1, 2, 2);
  REQUIRE(free_tree.fit(X, y).state().nodes[0].threshold == 0.5);
  // A leaf holding only the first row is now too small.
  REQUIRE(leafy.fit(X, y).state().nodes[0].threshold == 1.5);
  classical::DecisionTreeRegressor<double> unsplittable(5, 2, 4);
  REQUIRE(unsplittable.fit(X, y).state().nodes.size() == 1);
  REQUIRE_THROWS_AS(classical::DecisionTreeRegressor<double>(5, 2, 0),
                    std::invalid_argument);
}
