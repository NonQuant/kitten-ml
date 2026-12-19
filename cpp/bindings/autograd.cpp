#include "bindings.hpp"
#include <kittenlearn/autograd/grad_mode.hpp>
#include <memory>
#include <nanobind/stl/optional.h>
#include <vector>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using FloatTensor = Tensor<float>;

// A stack lets the same context manager object be entered again while active.
class NoGrad {
public:
  NoGrad() = default;
  // std::vector claims to be copyable, which makes nanobind try to copy it.
  NoGrad(const NoGrad &) = delete;
  void enter() { guards_.push_back(std::make_unique<NoGradGuard>()); }
  void exit() { guards_.pop_back(); }

private:
  std::vector<std::unique_ptr<NoGradGuard>> guards_;
};
std::optional<FloatTensor> grad_of(const FloatTensor &tensor) {
  if (!tensor.has_grad())
    return std::nullopt;
  return FloatTensor(kernels::Cpu<float>::copy(tensor.grad_buffer()));
}
} // namespace

void bind_autograd(nb::module_ &m, nb::class_<FloatTensor> &tensor) {
  tensor.def_prop_ro("requires_grad", &FloatTensor::requires_grad)
      .def_prop_ro("grad", &grad_of)
      .def("backward", [](const FloatTensor &self) { self.backward(); })
      .def("zero_grad", [](const FloatTensor &self) { self.zero_grad(); })
      .def("detach", &FloatTensor::detach);
  nb::class_<NoGrad>(m, "no_grad")
      .def(nb::init<>())
      .def("__enter__", &NoGrad::enter)
      .def("__exit__", [](NoGrad &self, const nb::args &) { self.exit(); });
}
} // namespace kittenlearn::bindings
