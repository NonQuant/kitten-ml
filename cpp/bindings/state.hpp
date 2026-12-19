#pragma once
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <utility>

namespace kittenlearn::bindings {
// State matrices must outlive the model, so Python always receives copies.
template <class T> nanobind::object copied(const T &value) {
  return nanobind::cast(value, nanobind::rv_policy::copy);
}
template <class T> T entry(const nanobind::dict &state, const char *key) {
  return nanobind::cast<T>(state[key]);
}
template <class Model>
void bind_state(nanobind::class_<Model> &model,
                nanobind::dict (*to_dict)(const typename Model::State &),
                void (*from_dict)(const nanobind::dict &,
                                  typename Model::State &)) {
  model.def("get_state",
            [to_dict](const Model &self) { return to_dict(self.state()); });
  model.def("set_state",
            [from_dict](Model &self, const nanobind::dict &values) {
              typename Model::State state;
              from_dict(values, state);
              self.set_state(std::move(state));
            });
}
} // namespace kittenlearn::bindings
