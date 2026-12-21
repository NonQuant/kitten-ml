#include "bindings.hpp"
#include <kittenlearn/metrics.hpp>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using Classes = Eigen::VectorXi;
using Values = Eigen::MatrixXd;
} // namespace

void bind_metrics(nb::module_ &m) {
  m.def("accuracy", &metrics::accuracy, nb::arg("truth"),
        nb::arg("prediction"));
  m.def(
      "confusion_matrix",
      [](const Classes &truth, const Classes &prediction) {
        auto result = metrics::confusion_matrix(truth, prediction);
        return std::make_tuple(std::move(result.counts),
                               std::move(result.labels));
      },
      nb::arg("truth"), nb::arg("prediction"));
  m.def(
      "class_scores",
      [](const Classes &truth, const Classes &prediction, int n_classes) {
        auto s = metrics::class_scores(truth, prediction, n_classes);
        return std::make_tuple(std::move(s.precision), std::move(s.recall),
                               std::move(s.f1), std::move(s.support));
      },
      nb::arg("truth"), nb::arg("prediction"), nb::arg("n_classes"));
  m.def("macro_average", &metrics::macro_average, nb::arg("per_class"));
  m.def("roc_auc", &metrics::roc_auc, nb::arg("is_positive"), nb::arg("score"));
  m.def("roc_auc_ovr", &metrics::roc_auc_ovr, nb::arg("truth"),
        nb::arg("scores"));
  m.def("mean_squared_error", &metrics::mean_squared_error, nb::arg("truth"),
        nb::arg("prediction"));
  m.def("mean_absolute_error", &metrics::mean_absolute_error, nb::arg("truth"),
        nb::arg("prediction"));
  m.def("root_mean_squared_error", &metrics::root_mean_squared_error,
        nb::arg("truth"), nb::arg("prediction"));
  m.def("r2_score", &metrics::r2_score, nb::arg("truth"),
        nb::arg("prediction"));
}
} // namespace kittenlearn::bindings
