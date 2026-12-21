#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/classical/pca.hpp>

#include <cmath>

TEST_CASE("PCA projects onto the highest-variance direction",
          "[classical][pca]") {
  kittenlearn::MatRM<double> X(5, 2);
  X << -2.0, -2.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0;

  kittenlearn::classical::PCA<double> model(1);
  const kittenlearn::MatRM<double> projected = model.fit_transform(X);

  REQUIRE(model.mean().isZero(1e-12));
  REQUIRE(model.covariance().isApprox(
      (Eigen::Matrix2d() << 2.5, 2.5, 2.5, 2.5).finished()));
  REQUIRE(std::abs(model.components()(0, 0)) ==
          Catch::Approx(1.0 / std::sqrt(2.0)));
  REQUIRE(model.explained_variance()(0) == Catch::Approx(5.0));
  REQUIRE(projected.rows() == X.rows());
  REQUIRE(projected.cols() == 1);
  REQUIRE(std::abs(projected.mean()) < 1e-12);
}

TEST_CASE("PCA rejects invalid component counts", "[classical][pca]") {
  REQUIRE_THROWS_AS(kittenlearn::classical::PCA<double>(0),
                    std::invalid_argument);
  kittenlearn::classical::PCA<double> model(3);
  REQUIRE_THROWS_AS(model.fit(kittenlearn::MatRM<double>::Ones(4, 2)),
                    std::invalid_argument);
}

TEST_CASE(
    "Float32 PCA accumulates covariance and centers large offsets in double",
    "[pca][float32]") {
  kittenlearn::MatRM<float> X(3, 2);
  X << 1e8f, 2e8f, 1e8f + 8, 2e8f + 16, 1e8f + 8, 2e8f + 32;
  kittenlearn::classical::PCA<> model(2);
  auto projected = model.fit_transform(X);
  kittenlearn::MatRM<double> wide = X.cast<double>();
  kittenlearn::MatRM<double> centered = wide.rowwise() - wide.colwise().mean();
  kittenlearn::MatRM<double> expected = centered.transpose() * centered / 2.0;
  REQUIRE(model.covariance().isApprox(expected, 1e-12));
  REQUIRE(projected.colwise().mean().isZero(2e-5f));
  REQUIRE(model.explained_variance_ratio().sum() == Catch::Approx(1));
  REQUIRE(model.explained_variance_ratio()(0) >=
          model.explained_variance_ratio()(1));
  kittenlearn::classical::PCA<> copy(2);
  copy.set_state(model.state());
  REQUIRE(copy.transform(X) == projected);
  auto bad = model.state();
  bad.mean.resize(2, 2);
  bad.mean.setZero();
  REQUIRE_THROWS_AS(copy.set_state(bad), std::invalid_argument);
  REQUIRE(copy.transform(X) == projected);
}
TEST_CASE(
    "PCA handles zero variance and retains ratios for truncated projections",
    "[pca]") {
  kittenlearn::MatRM<double> X = kittenlearn::MatRM<double>::Constant(4, 2, 3);
  kittenlearn::classical::PCA<double> model(1);
  REQUIRE(model.fit_transform(X).isZero());
  REQUIRE(model.explained_variance().isZero());
  REQUIRE(model.explained_variance_ratio().isZero());
  X << -2, -2, -1, -1, 1, 1, 2, 2;
  model.fit(X);
  REQUIRE(model.explained_variance_ratio()(0) == Catch::Approx(1));
}
TEST_CASE("PCA inverse transform reconstructs data within the kept components",
          "[classical][pca]") {
  kittenlearn::MatRM<double> X(4, 2);
  X << 1, 2, 2, 4, 3, 6, 4, 8;
  kittenlearn::classical::PCA<double> full(2), line(1);
  REQUIRE(full.fit(X).inverse_transform(full.transform(X)).isApprox(X, 1e-12));
  // The points lie on a line, so one component already reconstructs them.
  REQUIRE(line.fit(X).inverse_transform(line.transform(X)).isApprox(X, 1e-12));
  REQUIRE_THROWS_AS(line.inverse_transform(X), std::invalid_argument);
}
