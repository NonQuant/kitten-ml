#pragma once
#include <cstdint>
#include <kittenlearn/core/types.hpp>
namespace kittenlearn {
using Indices = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
struct SplitIndices {
  Indices train, val, test;
};
Indices shuffled_indices(Eigen::Index n, std::uint32_t seed);
// Partition sizes are ceil(test * n) and ceil(val * n); train takes the rest.
SplitIndices split_indices(Eigen::Index n, double test, double val,
                           std::uint32_t seed);
SplitIndices stratified_split_indices(const Eigen::Ref<const Labels> &y,
                                      int n_classes, double test, double val,
                                      std::uint32_t seed);
} // namespace kittenlearn
