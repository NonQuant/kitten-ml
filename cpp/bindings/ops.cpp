#include "bindings.hpp"
#include <kittenlearn/ops.hpp>
#include <nanobind/operators.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using FloatTensor = Tensor<float>;
using Dims = std::vector<std::size_t>;
using BinaryOp = FloatTensor (*)(const FloatTensor &, const FloatTensor &);

// The engine treats a 1-D tensor as a column; NumPy broadcasts it as a row.
FloatTensor as_row(const FloatTensor &a) {
  return a.shape().ndim() == 1 ? reshape(a, {1, a.shape()[0]}) : a;
}
Dims broadcast_dims(Dims a, Dims b) {
  if (a.size() < b.size())
    a.swap(b);
  const auto offset = a.size() - b.size();
  for (std::size_t i = 0; i < b.size(); ++i)
    if (a[offset + i] == 1)
      a[offset + i] = b[i];
  return a;
}
// Even a reshape that changes nothing costs a graph node and a gradient copy.
FloatTensor shaped(const FloatTensor &a, Dims dims) {
  return a.shape().dims() == dims ? a : reshape(a, Shape(std::move(dims)));
}
FloatTensor broadcast(BinaryOp op, const FloatTensor &a, const FloatTensor &b) {
  const auto out = op(as_row(a), as_row(b));
  return shaped(out, broadcast_dims(a.shape().dims(), b.shape().dims()));
}
FloatTensor matmul_any(const FloatTensor &a, const FloatTensor &b) {
  const auto a_ndim = a.shape().ndim(), b_ndim = b.shape().ndim();
  if (a_ndim == 0 || b_ndim == 0)
    throw std::invalid_argument("matmul does not accept scalars");
  const auto out = matmul(as_row(a), b);
  Dims dims;
  if (a_ndim == 2)
    dims.push_back(out.shape().rows());
  if (b_ndim == 2)
    dims.push_back(out.shape().cols());
  return shaped(out, std::move(dims));
}
int positive_axis(const FloatTensor &a, int axis) {
  const auto ndim = static_cast<int>(a.shape().ndim());
  if (axis < -ndim || axis >= ndim)
    throw std::invalid_argument("axis " + std::to_string(axis) +
                                " is out of range for " + std::to_string(ndim) +
                                " dimensions");
  return axis < 0 ? axis + ndim : axis;
}
template <class Reduce>
FloatTensor reduce(const FloatTensor &a, std::optional<int> axis, Reduce op) {
  if (!axis)
    return reshape(op(a, -1), Shape{});
  const int chosen = positive_axis(a, *axis);
  auto dims = a.shape().dims();
  dims.erase(dims.begin() + chosen);
  return reshape(op(a, chosen), Shape(std::move(dims)));
}
FloatTensor transposed(const FloatTensor &a) {
  return a.shape().ndim() < 2 ? a : transpose(a);
}

void bind_binary(nb::class_<FloatTensor> &tensor, const char *name,
                 const char *reflected, BinaryOp op) {
  tensor.def(
      name,
      [op](const FloatTensor &a, const FloatTensor &b) {
        return broadcast(op, a, b);
      },
      nb::is_operator());
  tensor.def(
      name,
      [op](const FloatTensor &a, float b) {
        return broadcast(op, a, FloatTensor(Shape{}, false, b));
      },
      nb::is_operator());
  tensor.def(
      reflected,
      [op](const FloatTensor &a, float b) {
        return broadcast(op, FloatTensor(Shape{}, false, b), a);
      },
      nb::is_operator());
}
} // namespace

void bind_ops(nb::class_<FloatTensor> &tensor) {
  bind_binary(tensor, "__add__", "__radd__", &operator+);
  bind_binary(tensor, "__sub__", "__rsub__", &operator-);
  bind_binary(tensor, "__mul__", "__rmul__", &operator*);
  bind_binary(tensor, "__truediv__", "__rtruediv__", &operator/);
  // Without this, NumPy would apply operators to a Tensor element by element.
  tensor.attr("__array_ufunc__") = nb::none();
  tensor.def("__matmul__", &matmul_any, nb::is_operator())
      .def("__neg__", [](const FloatTensor &a) { return -a; })
      .def("relu", [](const FloatTensor &a) { return relu(a); })
      .def("sigmoid", [](const FloatTensor &a) { return sigmoid(a); })
      .def("tanh", [](const FloatTensor &a) { return tanh(a); })
      .def("exp", [](const FloatTensor &a) { return exp(a); })
      .def("log", [](const FloatTensor &a) { return log(a); })
      .def(
          "pow", [](const FloatTensor &a, float e) { return pow(a, e); },
          nb::arg("exponent"))
      .def(
          "__pow__", [](const FloatTensor &a, float e) { return pow(a, e); },
          nb::is_operator())
      .def("transpose", &transposed)
      .def(
          "reshape",
          [](const FloatTensor &a, Dims shape) {
            return reshape(a, Shape(std::move(shape)));
          },
          nb::arg("shape"))
      .def(
          "sum",
          [](const FloatTensor &a, std::optional<int> axis) {
            return reduce(a, axis, &sum<float>);
          },
          nb::arg("axis") = nb::none())
      .def(
          "mean",
          [](const FloatTensor &a, std::optional<int> axis) {
            return reduce(a, axis, &mean<float>);
          },
          nb::arg("axis") = nb::none())
      .def(
          "softmax",
          [](const FloatTensor &a, int axis) {
            return softmax(a, positive_axis(a, axis));
          },
          nb::arg("axis") = -1)
      .def(
          "log_softmax",
          [](const FloatTensor &a, int axis) {
            return log_softmax(a, positive_axis(a, axis));
          },
          nb::arg("axis") = -1);
}
} // namespace kittenlearn::bindings
