#include "bindings.hpp"
#include "state.hpp"
#include <kittenlearn/classical/decision_tree.hpp>
#include <kittenlearn/classical/knn.hpp>
#include <kittenlearn/classical/logistic_regression.hpp>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using KNNClassifier = classical::KNNClassifier<float>;
using KNNRegressor = classical::KNNRegressor<float>;
using TreeClassifier = classical::DecisionTreeClassifier<float>;
using TreeRegressor = classical::DecisionTreeRegressor<float>;
using LinearRegression = classical::LinearRegression<float>;
using LogisticRegression = classical::LogisticRegression<float>;
using Tree = classical::TreeEngine<float>;
using Input = Eigen::Ref<const MatRM<float>>;
using LabelInput = Eigen::Ref<const Labels>;
using Indices = Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1>;
using Release = nb::call_guard<nb::gil_scoped_release>;

nb::dict to_dict(const KNNClassifier::State &state) {
  nb::dict values;
  values["X"] = copied(state.X);
  values["y"] = copied(state.y);
  values["n_classes"] = state.n_classes;
  return values;
}
void from_dict(const nb::dict &values, KNNClassifier::State &state) {
  state.X = entry<MatRM<float>>(values, "X");
  state.y = entry<Labels>(values, "y");
  state.n_classes = entry<int>(values, "n_classes");
}
nb::dict to_dict(const KNNRegressor::State &state) {
  nb::dict values;
  values["X"] = copied(state.X);
  values["y"] = copied(state.y);
  return values;
}
void from_dict(const nb::dict &values, KNNRegressor::State &state) {
  state.X = entry<MatRM<float>>(values, "X");
  state.y = entry<MatRM<float>>(values, "y");
}
nb::dict to_dict(const LinearRegression::State &state) {
  nb::dict values;
  values["coef"] = copied(state.coef);
  values["intercept"] = copied(state.intercept);
  return values;
}
void from_dict(const nb::dict &values, LinearRegression::State &state) {
  state.coef = entry<MatRM<float>>(values, "coef");
  state.intercept = entry<MatRM<float>>(values, "intercept");
}
nb::dict to_dict(const LogisticRegression::State &state) {
  nb::dict values;
  values["coef"] = copied(state.coef);
  values["intercept"] = copied(state.intercept);
  values["n_classes"] = state.n_classes;
  return values;
}
void from_dict(const nb::dict &values, LogisticRegression::State &state) {
  state.coef = entry<MatRM<float>>(values, "coef");
  state.intercept = entry<MatRM<float>>(values, "intercept");
  state.n_classes = entry<int>(values, "n_classes");
}
nb::dict to_dict(const Tree::State &state) {
  const auto n_nodes = static_cast<Eigen::Index>(state.nodes.size());
  Indices feature(n_nodes), left(n_nodes), right(n_nodes);
  Eigen::VectorXf threshold(n_nodes);
  Eigen::Matrix<bool, Eigen::Dynamic, 1> missing_left(n_nodes);
  MatRM<float> value(n_nodes, state.n_outputs);
  for (Eigen::Index i = 0; i < n_nodes; ++i) {
    const auto &node = state.nodes[static_cast<std::size_t>(i)];
    feature(i) = node.feature;
    left(i) = node.left;
    right(i) = node.right;
    threshold(i) = node.threshold;
    missing_left(i) = node.missing_left;
    value.row(i) = Eigen::Map<const Eigen::RowVectorXf>(node.value.data(),
                                                        state.n_outputs);
  }
  nb::dict values;
  values["n_features"] = state.n_features;
  values["n_outputs"] = state.n_outputs;
  values["feature"] = copied(feature);
  values["left"] = copied(left);
  values["right"] = copied(right);
  values["threshold"] = copied(threshold);
  values["missing_left"] = copied(missing_left);
  values["value"] = copied(value);
  return values;
}
void from_dict(const nb::dict &values, Tree::State &state) {
  const auto feature = entry<Indices>(values, "feature");
  const auto left = entry<Indices>(values, "left");
  const auto right = entry<Indices>(values, "right");
  const auto threshold = entry<Eigen::VectorXf>(values, "threshold");
  const auto missing_left =
      entry<Eigen::Matrix<bool, Eigen::Dynamic, 1>>(values, "missing_left");
  const auto value = entry<MatRM<float>>(values, "value");
  const auto n_nodes = feature.size();
  if (left.size() != n_nodes || right.size() != n_nodes ||
      threshold.size() != n_nodes || missing_left.size() != n_nodes ||
      value.rows() != n_nodes)
    throw std::invalid_argument("tree state arrays differ in length");
  state.n_features = entry<Eigen::Index>(values, "n_features");
  state.n_outputs = entry<Eigen::Index>(values, "n_outputs");
  for (Eigen::Index i = 0; i < n_nodes; ++i) {
    const float *row = value.row(i).data();
    state.nodes.push_back({feature(i), left(i), right(i), threshold(i),
                           std::vector<float>(row, row + value.cols()),
                           missing_left(i)});
  }
}

template <class Model>
nb::class_<Model> bind_neighbors(nb::module_ &m, const char *name) {
  nb::class_<Model> model(m, name);
  model.def(nb::init<Eigen::Index>(), nb::arg("n_neighbors") = 5);
  model.attr("supports_nan") = true;
  bind_state(model, &to_dict, &from_dict);
  return model;
}
template <class Model>
nb::class_<Model> bind_tree(nb::module_ &m, const char *name) {
  nb::class_<Model> model(m, name);
  model.def(nb::init<int, int, int>(), nb::arg("max_depth") = 20,
            nb::arg("min_samples_split") = 2, nb::arg("min_samples_leaf") = 1);
  model.attr("supports_nan") = true;
  bind_state(model, &to_dict, &from_dict);
  return model;
}
template <class Model>
nb::class_<Model> bind_linear(nb::module_ &m, const char *name,
                              float learning_rate) {
  nb::class_<Model> model(m, name);
  model.def(nb::init<float, int, float>(),
            nb::arg("learning_rate") = learning_rate,
            nb::arg("iterations") = 1000, nb::arg("l2") = 0.0F);
  model.attr("supports_nan") = false;
  bind_state(model, &to_dict, &from_dict);
  return model;
}
template <class Model> void bind_classifier_methods(nb::class_<Model> &model) {
  model
      .def(
          "fit",
          [](Model &self, Input X, const LabelInput &y, int n_classes) {
            self.fit(X, y, n_classes);
          },
          nb::arg("X"), nb::arg("y"), nb::arg("n_classes"), Release())
      .def(
          "predict", [](const Model &self, Input X) { return self.predict(X); },
          nb::arg("X"), Release())
      .def(
          "predict_proba",
          [](const Model &self, Input X) { return self.predict_proba(X); },
          nb::arg("X"), Release());
}
template <class Model> void bind_regressor_methods(nb::class_<Model> &model) {
  model
      .def(
          "fit", [](Model &self, Input X, Input y) { self.fit(X, y); },
          nb::arg("X"), nb::arg("y"), Release())
      .def(
          "predict", [](const Model &self, Input X) { return self.predict(X); },
          nb::arg("X"), Release());
}
} // namespace

void bind_supervised(nb::module_ &m) {
  auto knn_classifier = bind_neighbors<KNNClassifier>(m, "KNNClassifier");
  bind_classifier_methods(knn_classifier);
  auto knn_regressor = bind_neighbors<KNNRegressor>(m, "KNNRegressor");
  bind_regressor_methods(knn_regressor);
  auto tree_classifier = bind_tree<TreeClassifier>(m, "DecisionTreeClassifier");
  bind_classifier_methods(tree_classifier);
  auto tree_regressor = bind_tree<TreeRegressor>(m, "DecisionTreeRegressor");
  bind_regressor_methods(tree_regressor);
  auto linear = bind_linear<LinearRegression>(m, "LinearRegression", 0.01F);
  bind_regressor_methods(linear);
  auto logistic =
      bind_linear<LogisticRegression>(m, "LogisticRegression", 0.1F);
  bind_classifier_methods(logistic);
}
} // namespace kittenlearn::bindings
