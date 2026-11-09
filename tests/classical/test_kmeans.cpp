#include <catch2/catch_test_macros.hpp>
#include <kittenlearn/classical/kmeans.hpp>

TEST_CASE("K-Means finds separated cluster centroids", "[classical][kmeans]") {
  kittenlearn::MatRM<double> X(6, 2);
  X << -5.0, -5.0, -5.0, -4.0, -4.0, -5.0, 5.0, 5.0, 5.0, 4.0, 4.0, 5.0;

  kittenlearn::classical::KMeans<double> model(2, 100, 1e-10, 8);
  model.fit(X);

  REQUIRE(model.n_iterations() <= 100);
  REQUIRE(model.inertia() < 3.0);
  REQUIRE((model.labels().head(3).array() == model.labels()(0)).all());
  REQUIRE((model.labels().tail(3).array() == model.labels()(3)).all());
  REQUIRE(model.labels()(0) != model.labels()(3));

  kittenlearn::MatRM<double> queries(2, 2);
  queries << -4.8, -4.8, 4.8, 4.8;
  const Eigen::VectorXi predictions = model.predict(queries);
  REQUIRE(predictions(0) != predictions(1));
}

TEST_CASE("K-Means is reproducible for a fixed seed", "[classical][kmeans]") {
  kittenlearn::MatRM<double> X = kittenlearn::MatRM<double>::Random(20, 3);
  kittenlearn::classical::KMeans<double> first(3, 50, 1e-6, 42);
  kittenlearn::classical::KMeans<double> second(3, 50, 1e-6, 42);
  first.fit(X);
  second.fit(X);
  REQUIRE(first.centroids().isApprox(second.centroids()));
  REQUIRE(first.labels() == second.labels());
}

TEST_CASE("KMeans restarts choose the lowest final inertia", "[kmeans]") {
  kittenlearn::MatRM<double> X(12, 2);
  X << 0, 0, 0, 1, 1, 0, 3, 3, 3, 4, 4, 3, 10, 0, 10, 1, 11, 0, 0, 10, 1, 10, 0,
      11;
  kittenlearn::classical::KMeans<double> one(3, 30, 1e-8, 42, 1),
      many(3, 30, 1e-8, 42, 8);
  one.fit(X);
  many.fit(X);
  REQUIRE(many.inertia() <= one.inertia());
  double expected = 0;
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    expected +=
        (X.row(i) - many.centroids().row(many.labels()(i))).squaredNorm();
  REQUIRE(std::abs(many.inertia() - expected) < 1e-10);
  REQUIRE(many.predict(X) == many.labels());
  kittenlearn::classical::KMeans<double> restored(3);
  restored.set_state(many.state());
  REQUIRE(restored.predict(X) == many.predict(X));
}
TEST_CASE("KMeans++ selects distinct separated data and tolerates duplicates",
          "[kmeans]") {
  kittenlearn::MatRM<float> X(6, 1);
  X << 0, 0, 0, 100, 100, 100;
  kittenlearn::classical::KMeans<> model(2, 1, 0, 3, 1);
  model.fit(X);
  REQUIRE(model.inertia() == 0);
  REQUIRE(model.labels()(0) != model.labels()(5));
  X.setConstant(7);
  model.fit(X);
  REQUIRE(model.inertia() == 0);
  REQUIRE(model.centroids().allFinite());
  REQUIRE_THROWS_AS((kittenlearn::classical::KMeans<>(2, 30, 0, 0, 0)),
                    std::invalid_argument);
  auto bad = model.state();
  bad.labels(0) = 2;
  REQUIRE_THROWS_AS(model.set_state(bad), std::invalid_argument);
}
