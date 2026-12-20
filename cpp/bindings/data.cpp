#include "bindings.hpp"
#include <kittenlearn/core/sampling.hpp>
#include <kittenlearn/datasets/generators.hpp>
#include <kittenlearn/preprocessing/statistics.hpp>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using Stats = preprocessing::ColumnStatistics<float>;
using Input = Stats::Input;
using Release = nb::call_guard<nb::gil_scoped_release>;

std::tuple<Indices, Indices, Indices> as_tuple(SplitIndices split) {
  return {std::move(split.train), std::move(split.val), std::move(split.test)};
}
std::tuple<MatRM<double>, Eigen::VectorXd> as_tuple(datasets::Generated data) {
  return {std::move(data.X), std::move(data.y)};
}
} // namespace

void bind_data(nb::module_ &m) {
  m.def("shuffled_indices", &shuffled_indices, nb::arg("n"), nb::arg("seed"));
  m.def(
      "split_indices",
      [](Eigen::Index n, double test, double val, std::uint32_t seed) {
        return as_tuple(split_indices(n, test, val, seed));
      },
      nb::arg("n"), nb::arg("test"), nb::arg("val"), nb::arg("seed"));
  m.def(
      "stratified_split_indices",
      [](const Eigen::Ref<const Labels> &y, int n_classes, double test,
         double val, std::uint32_t seed) {
        return as_tuple(
            stratified_split_indices(y, n_classes, test, val, seed));
      },
      nb::arg("y"), nb::arg("n_classes"), nb::arg("test"), nb::arg("val"),
      nb::arg("seed"));

  m.def(
      "make_blobs",
      [](Eigen::Index n_samples, Eigen::Index n_centers,
         Eigen::Index n_features, double cluster_std, std::uint32_t seed) {
        return as_tuple(datasets::make_blobs(n_samples, n_centers, n_features,
                                             cluster_std, seed));
      },
      nb::arg("n_samples"), nb::arg("n_centers"), nb::arg("n_features"),
      nb::arg("cluster_std"), nb::arg("seed"));
  m.def(
      "make_moons",
      [](Eigen::Index n_samples, double noise, std::uint32_t seed) {
        return as_tuple(datasets::make_moons(n_samples, noise, seed));
      },
      nb::arg("n_samples"), nb::arg("noise"), nb::arg("seed"));
  m.def(
      "make_xor",
      [](Eigen::Index n_samples, double noise, std::uint32_t seed) {
        return as_tuple(datasets::make_xor(n_samples, noise, seed));
      },
      nb::arg("n_samples"), nb::arg("noise"), nb::arg("seed"));
  m.def(
      "make_regression",
      [](Eigen::Index n_samples, Eigen::Index n_features, double noise,
         std::uint32_t seed) {
        return as_tuple(
            datasets::make_regression(n_samples, n_features, noise, seed));
      },
      nb::arg("n_samples"), nb::arg("n_features"), nb::arg("noise"),
      nb::arg("seed"));

  m.def("nan_mean", &Stats::mean, nb::arg("X"), Release());
  m.def("nan_std", &Stats::std, nb::arg("X"), Release());
  m.def("nan_min", &Stats::min, nb::arg("X"), Release());
  m.def("nan_max", &Stats::max, nb::arg("X"), Release());
  m.def("nan_median", &Stats::median, nb::arg("X"), Release());
  m.def("nan_most_frequent", &Stats::most_frequent, nb::arg("X"), Release());
  m.def("scale_columns", &Stats::scale_columns, nb::arg("X"), nb::arg("shift"),
        nb::arg("scale"), Release());
  m.def("fill_nan", &Stats::fill_nan, nb::arg("X"), nb::arg("values"),
        Release());
}
} // namespace kittenlearn::bindings
