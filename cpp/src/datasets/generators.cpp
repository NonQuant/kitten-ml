#include <algorithm>
#include <cmath>
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/datasets/generators.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace kittenlearn::datasets {
namespace {
constexpr double pi = 3.14159265358979323846;

void require_rows(Eigen::Index n_samples) {
  if (n_samples <= 0)
    throw std::invalid_argument("n_samples must be positive, got " +
                                std::to_string(n_samples));
}
void require_noise(double noise, const char *name) {
  if (!std::isfinite(noise) || noise < 0.0)
    throw std::invalid_argument(std::string(name) +
                                " must be finite and non-negative");
}
void add_noise(MatRM<double> &X, double noise, Random &rng) {
  // A normal distribution needs a positive standard deviation; libstdc++
  // aborts on zero when its assertions are on.
  if (noise == 0.0)
    return;
  std::normal_distribution<double> distribution(0.0, noise);
  for (Eigen::Index i = 0; i < X.size(); ++i)
    X.data()[i] += distribution(rng.engine());
}
Generated shuffled_rows(const Generated &data, Random &rng) {
  std::vector<Eigen::Index> order(static_cast<std::size_t>(data.X.rows()));
  std::iota(order.begin(), order.end(), Eigen::Index{0});
  std::shuffle(order.begin(), order.end(), rng.engine());
  Generated result{MatRM<double>(data.X.rows(), data.X.cols()),
                   Eigen::VectorXd(data.y.size())};
  for (Eigen::Index row = 0; row < data.X.rows(); ++row) {
    const auto source = order[static_cast<std::size_t>(row)];
    result.X.row(row) = data.X.row(source);
    result.y(row) = data.y(source);
  }
  return result;
}
} // namespace

Generated make_blobs(Eigen::Index n_samples, Eigen::Index n_centers,
                     Eigen::Index n_features, double cluster_std,
                     std::uint32_t seed) {
  require_rows(n_samples);
  if (n_centers <= 0)
    throw std::invalid_argument("n_centers must be positive");
  if (n_features <= 0)
    throw std::invalid_argument("n_features must be positive");
  require_noise(cluster_std, "cluster_std");
  Random rng(seed);
  std::uniform_real_distribution<double> centre_distribution(-10.0, 10.0);
  MatRM<double> centres(n_centers, n_features);
  for (Eigen::Index i = 0; i < centres.size(); ++i)
    centres.data()[i] = centre_distribution(rng.engine());
  std::vector<Eigen::Index> labels(static_cast<std::size_t>(n_samples));
  for (Eigen::Index row = 0; row < n_samples; ++row)
    labels[static_cast<std::size_t>(row)] = row % n_centers;
  std::shuffle(labels.begin(), labels.end(), rng.engine());
  Generated result{MatRM<double>(n_samples, n_features),
                   Eigen::VectorXd(n_samples)};
  for (Eigen::Index row = 0; row < n_samples; ++row) {
    const auto label = labels[static_cast<std::size_t>(row)];
    result.X.row(row) = centres.row(label);
    result.y(row) = static_cast<double>(label);
  }
  add_noise(result.X, cluster_std, rng);
  return result;
}

Generated make_moons(Eigen::Index n_samples, double noise, std::uint32_t seed) {
  require_rows(n_samples);
  require_noise(noise, "noise");
  const Eigen::Index n_outer = n_samples / 2;
  const Eigen::Index n_inner = n_samples - n_outer;
  Generated moons{MatRM<double>(n_samples, 2), Eigen::VectorXd(n_samples)};
  const Eigen::VectorXd outer = Eigen::VectorXd::LinSpaced(n_outer, 0.0, pi);
  const Eigen::VectorXd inner = Eigen::VectorXd::LinSpaced(n_inner, 0.0, pi);
  for (Eigen::Index i = 0; i < n_outer; ++i) {
    moons.X.row(i) << std::cos(outer(i)), std::sin(outer(i));
    moons.y(i) = 0.0;
  }
  for (Eigen::Index i = 0; i < n_inner; ++i) {
    moons.X.row(n_outer + i) << 1.0 - std::cos(inner(i)),
        0.5 - std::sin(inner(i));
    moons.y(n_outer + i) = 1.0;
  }
  Random rng(seed);
  auto result = shuffled_rows(moons, rng);
  add_noise(result.X, noise, rng);
  return result;
}

Generated make_xor(Eigen::Index n_samples, double noise, std::uint32_t seed) {
  require_rows(n_samples);
  require_noise(noise, "noise");
  Generated corners{MatRM<double>(n_samples, 2), Eigen::VectorXd(n_samples)};
  for (Eigen::Index row = 0; row < n_samples; ++row) {
    const auto corner = row % 4;
    corners.X.row(row) << static_cast<double>(corner / 2),
        static_cast<double>(corner % 2);
    corners.y(row) = static_cast<double>((corner / 2) ^ (corner % 2));
  }
  Random rng(seed);
  auto result = shuffled_rows(corners, rng);
  add_noise(result.X, noise, rng);
  return result;
}

Generated make_regression(Eigen::Index n_samples, Eigen::Index n_features,
                          double noise, std::uint32_t seed) {
  require_rows(n_samples);
  if (n_features <= 0)
    throw std::invalid_argument("n_features must be positive");
  require_noise(noise, "noise");
  Random rng(seed);
  std::normal_distribution<double> distribution(0.0, 1.0);
  Eigen::VectorXd coefficients(n_features);
  for (Eigen::Index i = 0; i < n_features; ++i)
    coefficients(i) = distribution(rng.engine());
  Generated result{MatRM<double>(n_samples, n_features),
                   Eigen::VectorXd(n_samples)};
  for (Eigen::Index i = 0; i < result.X.size(); ++i)
    result.X.data()[i] = distribution(rng.engine());
  result.y = result.X * coefficients;
  for (Eigen::Index row = 0; row < n_samples; ++row)
    result.y(row) += noise * distribution(rng.engine());
  return result;
}
} // namespace kittenlearn::datasets
