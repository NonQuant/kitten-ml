#pragma once
#include <cstdint>
#include <kittenlearn/core/types.hpp>
namespace kittenlearn::datasets {
struct Generated {
  MatRM<double> X;
  Eigen::VectorXd y;
};
// Centres are drawn uniformly from [-10, 10] in every feature; class labels
// are balanced and in a random order.
Generated make_blobs(Eigen::Index n_samples, Eigen::Index n_centers,
                     Eigen::Index n_features, double cluster_std,
                     std::uint32_t seed);
// Two interleaving half circles, as in scikit-learn's make_moons.
Generated make_moons(Eigen::Index n_samples, double noise, std::uint32_t seed);
// Rows cycle through the corners of the unit square, labelled x0 XOR x1.
Generated make_xor(Eigen::Index n_samples, double noise, std::uint32_t seed);
Generated make_regression(Eigen::Index n_samples, Eigen::Index n_features,
                          double noise, std::uint32_t seed);
} // namespace kittenlearn::datasets
