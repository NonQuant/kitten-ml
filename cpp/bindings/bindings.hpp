#pragma once
// Python.h has to be included before any standard header.
#include <nanobind/nanobind.h>

#include <kittenlearn/tensor.hpp>

namespace kittenlearn::bindings {
void bind_errors();
void bind_tensor(nanobind::module_ &m);
void bind_supervised(nanobind::module_ &m);
void bind_unsupervised(nanobind::module_ &m);
void bind_data(nanobind::module_ &m);
void bind_metrics(nanobind::module_ &m);
void bind_nn(nanobind::module_ &m);
void bind_autograd(nanobind::module_ &m,
                   nanobind::class_<Tensor<float>> &tensor);
void bind_ops(nanobind::class_<Tensor<float>> &tensor);
} // namespace kittenlearn::bindings
