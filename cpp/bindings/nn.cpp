#include "bindings.hpp"
#include <algorithm>
#include <kittenlearn/nn/linear.hpp>
#include <kittenlearn/ops.hpp>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

namespace kittenlearn::bindings {
namespace {
using FloatTensor = Tensor<float>;
using Cpu = kernels::Cpu<float>;
using LabelInput = Eigen::Ref<const Labels>;
using ArrayInput = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;

// Optimizers keep a reference to each parameter, so new values are written into
// its buffer instead of replacing the tensor.
void assign(FloatTensor &tensor, const ArrayInput &values) {
  auto &buffer = tensor.mutable_buffer();
  if (values.size() != buffer.shape.size())
    throw std::invalid_argument("assigned values differ in size");
  std::copy_n(values.data(), values.size(), buffer.storage.data());
}

void sgd_step(FloatTensor &parameter, FloatTensor &velocity, float rate,
              float momentum, float weight_decay) {
  Cpu::sgd_step(parameter.mutable_buffer(), parameter.grad_buffer(),
                velocity.mutable_buffer(), rate, momentum, weight_decay);
}
void adam_step(FloatTensor &parameter, FloatTensor &first, FloatTensor &second,
               std::uint64_t step, float rate, float beta1, float beta2,
               float epsilon, float weight_decay) {
  Cpu::adam_step(parameter.mutable_buffer(), parameter.grad_buffer(),
                 first.mutable_buffer(), second.mutable_buffer(), step, rate,
                 beta1, beta2, epsilon, weight_decay);
}
} // namespace

void bind_nn(nb::module_ &m) {
  m.def("mse_loss", &mse_loss<float>, nb::arg("prediction"), nb::arg("target"));
  m.def(
      "cross_entropy",
      [](const FloatTensor &logits, const LabelInput &labels) {
        return cross_entropy(logits, Labels(labels));
      },
      nb::arg("logits"), nb::arg("labels"));
  m.def("bce_with_logits", &bce_with_logits<float>, nb::arg("logits"),
        nb::arg("target"));
  m.def(
      "kaiming_normal",
      [](int in_features, int out_features, std::uint32_t seed) {
        return nn::Linear<float>(in_features, out_features, seed).W.detach();
      },
      nb::arg("in_features"), nb::arg("out_features"), nb::arg("seed"));
  m.def("assign", &assign, nb::arg("tensor"), nb::arg("values"));
  m.def("all_finite", &FloatTensor::all_finite, nb::arg("tensor"));
  m.def("has_grad", &FloatTensor::has_grad, nb::arg("tensor"));
  m.def("sgd_step", &sgd_step, nb::arg("parameter"), nb::arg("velocity"),
        nb::arg("rate"), nb::arg("momentum"), nb::arg("weight_decay"));
  m.def("adam_step", &adam_step, nb::arg("parameter"), nb::arg("first"),
        nb::arg("second"), nb::arg("step"), nb::arg("rate"), nb::arg("beta1"),
        nb::arg("beta2"), nb::arg("epsilon"), nb::arg("weight_decay"));
}
} // namespace kittenlearn::bindings
