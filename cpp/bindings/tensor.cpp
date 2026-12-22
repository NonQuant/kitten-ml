#include "bindings.hpp"
#include <algorithm>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using FloatTensor = Tensor<float>;
using ArrayInput = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
using NumpyArray = nb::ndarray<nb::numpy, float>;

FloatTensor from_array(const ArrayInput &array, bool requires_grad) {
  std::vector<std::size_t> dims(array.ndim());
  for (std::size_t i = 0; i < dims.size(); ++i)
    dims[i] = array.shape(i);
  kernels::Array<float> data{Shape(std::move(dims))};
  std::copy_n(array.data(), array.size(), data.storage.data());
  return FloatTensor(std::move(data), requires_grad);
}
NumpyArray to_numpy(const FloatTensor &tensor) {
  const auto &buffer = tensor.buffer();
  auto *values = new float[buffer.shape.size()];
  std::copy_n(buffer.storage.data(), buffer.shape.size(), values);
  nb::capsule owner(values,
                    [](void *p) noexcept { delete[] static_cast<float *>(p); });
  return NumpyArray(values, buffer.shape.ndim(), buffer.shape.dims().data(),
                    owner);
}
nb::tuple shape_of(const FloatTensor &tensor) {
  nb::list dims;
  for (auto dim : tensor.shape().dims())
    dims.append(dim);
  return nb::tuple(dims);
}
std::string repr(const FloatTensor &tensor) {
  return "Tensor(shape=" + std::string(nb::str(shape_of(tensor)).c_str()) +
         ", dtype=float32" +
         (tensor.requires_grad() ? ", requires_grad=True)" : ")");
}
} // namespace

void bind_tensor(nb::module_ &m) {
  nb::class_<FloatTensor> tensor(m, "Tensor");
  tensor
      .def(
          "__init__",
          [](FloatTensor *self, const ArrayInput &data, bool requires_grad) {
            new (self) FloatTensor(from_array(data, requires_grad));
          },
          nb::arg("data"), nb::kw_only(), nb::arg("requires_grad") = false)
      .def_prop_ro("shape", &shape_of)
      .def_prop_ro("dtype",
                   [](const FloatTensor &) {
                     return nb::module_::import_("numpy").attr("dtype")(
                         "float32");
                   })
      .def("numpy", &to_numpy)
      .def(
          "__deepcopy__",
          [](const FloatTensor &self, const nb::dict &) {
            return FloatTensor(kernels::Cpu<float>::copy(self.buffer()),
                               self.requires_grad());
          },
          nb::arg("memo"))
      .def("item", &FloatTensor::item)
      .def("__repr__", &repr);
  bind_ops(tensor);
  bind_autograd(m, tensor);
}
} // namespace kittenlearn::bindings
