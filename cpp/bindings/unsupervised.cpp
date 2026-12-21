#include "bindings.hpp"
#include "state.hpp"
#include <kittenlearn/classical/kmeans.hpp>
#include <kittenlearn/classical/pca.hpp>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using KMeans = classical::KMeans<float>;
using PCA = classical::PCA<float>;
using Input = Eigen::Ref<const MatRM<float>>;
using Release = nb::call_guard<nb::gil_scoped_release>;

nb::dict to_dict(const KMeans::State &state) {
  nb::dict values;
  values["centroids"] = copied(state.centroids);
  values["labels"] = copied(state.labels);
  values["inertia"] = state.inertia;
  values["n_iterations"] = state.n_iterations;
  return values;
}
void from_dict(const nb::dict &values, KMeans::State &state) {
  state.centroids = entry<MatRM<float>>(values, "centroids");
  state.labels = entry<Labels>(values, "labels");
  state.inertia = entry<double>(values, "inertia");
  state.n_iterations = entry<Eigen::Index>(values, "n_iterations");
}
nb::dict to_dict(const PCA::State &state) {
  nb::dict values;
  values["mean"] = copied(state.mean);
  values["covariance"] = copied(state.covariance);
  values["explained_variance"] = copied(state.explained_variance);
  values["explained_variance_ratio"] = copied(state.explained_variance_ratio);
  values["components"] = copied(state.components);
  return values;
}
void from_dict(const nb::dict &values, PCA::State &state) {
  state.mean = entry<MatRM<double>>(values, "mean");
  state.covariance = entry<MatRM<double>>(values, "covariance");
  state.explained_variance = entry<MatRM<double>>(values, "explained_variance");
  state.explained_variance_ratio =
      entry<MatRM<double>>(values, "explained_variance_ratio");
  state.components = entry<MatRM<float>>(values, "components");
}
} // namespace

void bind_unsupervised(nb::module_ &m) {
  nb::class_<KMeans> kmeans(m, "KMeans");
  kmeans
      .def(nb::init<Eigen::Index, Eigen::Index, double, std::uint32_t, int>(),
           nb::arg("n_clusters"), nb::arg("max_iterations") = 300,
           nb::arg("tolerance") = 1e-4, nb::arg("seed") = 0,
           nb::arg("n_init") = 10)
      .def(
          "fit", [](KMeans &self, Input X) { self.fit(X); }, nb::arg("X"),
          Release())
      .def(
          "predict",
          [](const KMeans &self, Input X) { return self.predict(X); },
          nb::arg("X"), Release());
  kmeans.attr("supports_nan") = false;
  bind_state(kmeans, &to_dict, &from_dict);

  nb::class_<PCA> pca(m, "PCA");
  pca.def(nb::init<Eigen::Index>(), nb::arg("n_components"))
      .def(
          "fit", [](PCA &self, Input X) { self.fit(X); }, nb::arg("X"),
          Release())
      .def(
          "transform",
          [](const PCA &self, Input X) { return self.transform(X); },
          nb::arg("X"), Release())
      .def(
          "inverse_transform",
          [](const PCA &self, Input Z) { return self.inverse_transform(Z); },
          nb::arg("Z"), Release());
  pca.attr("supports_nan") = false;
  bind_state(pca, &to_dict, &from_dict);
}
} // namespace kittenlearn::bindings
