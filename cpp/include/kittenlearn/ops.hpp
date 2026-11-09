#pragma once
#include <kittenlearn/tensor.hpp>

namespace kittenlearn {
template <class T>
Tensor<T> binary_op(const Tensor<T> &a, const Tensor<T> &b,
                    kernels::Binary op) {
  using C = kernels::Cpu<T>;
  auto av = C::copy(a.buffer()), bv = C::copy(b.buffer());
  return Tensor<T>::operation(
      C::binary(av, bv, op), {a, b}, [a, b, av, bv, op](const auto &g) {
        if (a.requires_grad())
          a.accumulate(C::binary_grad(g, av, bv, op, true));
        if (b.requires_grad())
          b.accumulate(C::binary_grad(g, av, bv, op, false));
      });
}
template <class T> Tensor<T> operator+(const Tensor<T> &a, const Tensor<T> &b) {
  return binary_op(a, b, kernels::Binary::Add);
}
template <class T> Tensor<T> operator-(const Tensor<T> &a, const Tensor<T> &b) {
  return binary_op(a, b, kernels::Binary::Sub);
}
template <class T> Tensor<T> operator*(const Tensor<T> &a, const Tensor<T> &b) {
  return binary_op(a, b, kernels::Binary::Mul);
}
template <class T> Tensor<T> operator/(const Tensor<T> &a, const Tensor<T> &b) {
  return binary_op(a, b, kernels::Binary::Div);
}
template <class T>
Tensor<T> unary_op(const Tensor<T> &a, kernels::Unary op, T exponent = T(1)) {
  using C = kernels::Cpu<T>;
  auto av = C::copy(a.buffer()), out = C::unary(av, op, exponent);
  auto saved = C::copy(out);
  return Tensor<T>::operation(
      out, {a}, [a, av, saved, op, exponent](const auto &g) {
        a.accumulate(C::unary_grad(g, av, saved, op, exponent));
      });
}
template <class T> Tensor<T> operator-(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Neg);
}
template <class T> Tensor<T> neg(const Tensor<T> &a) { return -a; }
template <class T> Tensor<T> relu(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Relu);
}
template <class T> Tensor<T> sigmoid(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Sigmoid);
}
template <class T> Tensor<T> log(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Log);
}
template <class T> Tensor<T> exp(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Exp);
}
template <class T> Tensor<T> tanh(const Tensor<T> &a) {
  return unary_op(a, kernels::Unary::Tanh);
}
template <class T, class U, std::enable_if_t<std::is_arithmetic_v<U>, int> = 0>
Tensor<T> pow(const Tensor<T> &a, U exponent) {
  return unary_op(a, kernels::Unary::Pow, static_cast<T>(exponent));
}
template <class T> Tensor<T> matmul(const Tensor<T> &a, const Tensor<T> &b) {
  using C = kernels::Cpu<T>;
  auto av = C::copy(a.buffer()), bv = C::copy(b.buffer());
  return Tensor<T>::operation(C::matmul(av, bv), {a, b},
                              [a, b, av, bv](const auto &g) {
                                if (a.requires_grad()) {
                                  auto back = C::matmul(g, C::transpose(bv));
                                  back.shape = a.shape();
                                  a.accumulate(back);
                                }
                                if (b.requires_grad()) {
                                  auto back = C::matmul(C::transpose(av), g);
                                  back.shape = b.shape();
                                  b.accumulate(back);
                                }
                              });
}
template <class T> Tensor<T> transpose(const Tensor<T> &a) {
  return Tensor<T>::operation(kernels::Cpu<T>::transpose(a.buffer()), {a},
                              [a](const auto &g) {
                                auto back = kernels::Cpu<T>::transpose(g);
                                back.shape = a.shape();
                                a.accumulate(back);
                              });
}
template <class T> Tensor<T> sum(const Tensor<T> &a, int axis = -1) {
  return Tensor<T>::operation(
      kernels::Cpu<T>::sum(a.buffer(), axis), {a}, [a](const auto &g) {
        a.accumulate(kernels::Cpu<T>::expand(g, a.shape()));
      });
}
template <class T> Tensor<T> mean(const Tensor<T> &a, int axis = -1) {
  if (axis < -1 || axis > 1)
    throw std::invalid_argument("axis must be -1, 0 or 1");
  const auto count = axis == -1
                         ? a.shape().size()
                         : (axis == 0 ? a.shape().rows() : a.shape().cols());
  if (!count)
    throw std::invalid_argument("mean of empty axis");
  auto out = sum(a, axis);
  T scale = T(1) / static_cast<T>(count);
  return Tensor<T>::operation(kernels::Cpu<T>::scale(out.buffer(), scale),
                              {out}, [out, scale](const auto &g) {
                                out.accumulate(
                                    kernels::Cpu<T>::scale(g, scale));
                              });
}
template <class T>
Tensor<T> normalized_exp(const Tensor<T> &a, int axis, bool logarithmic) {
  auto out = kernels::Cpu<T>::softmax(a.buffer(), axis, logarithmic);
  auto saved = kernels::Cpu<T>::copy(out);
  return Tensor<T>::operation(
      out, {a}, [a, saved, axis, logarithmic](const auto &g) {
        a.accumulate(
            kernels::Cpu<T>::softmax_grad(g, saved, axis, logarithmic));
      });
}
template <class T> Tensor<T> softmax(const Tensor<T> &a, int axis = 1) {
  return normalized_exp(a, axis, false);
}
template <class T> Tensor<T> log_softmax(const Tensor<T> &a, int axis = 1) {
  return normalized_exp(a, axis, true);
}
template <class T> Tensor<T> reshape(const Tensor<T> &a, Shape shape) {
  if (a.shape().size() != shape.size())
    throw std::invalid_argument("reshape changes tensor size");
  auto out = a.buffer();
  out.shape = std::move(shape);
  return Tensor<T>::operation(out, {a}, [a](const auto &g) {
    auto back = g;
    back.shape = a.shape();
    a.accumulate(back);
  });
}
template <class T>
Tensor<T> fused_loss(const Tensor<T> &a, const Tensor<T> &b,
                     kernels::Loss kind) {
  using C = kernels::Cpu<T>;
  auto result = C::loss(a.buffer(), b.buffer(), kind);
  return Tensor<T>::operation(result.value, {a, b},
                              [a, b, left = result.left_grad,
                               right = result.right_grad](const auto &g) {
                                const T upstream = C::item(g);
                                if (a.requires_grad())
                                  a.accumulate(C::scale(left, upstream));
                                if (b.requires_grad())
                                  b.accumulate(C::scale(right, upstream));
                              });
}
template <class T> Tensor<T> mse_loss(const Tensor<T> &a, const Tensor<T> &b) {
  return fused_loss(a, b, kernels::Loss::MSE);
}
template <class T>
Tensor<T> cross_entropy(const Tensor<T> &a, const Tensor<T> &b) {
  return fused_loss(a, b, kernels::Loss::CrossEntropy);
}
template <class T>
Tensor<T> cross_entropy(const Tensor<T> &logits, const Labels &labels) {
  if (static_cast<std::size_t>(labels.size()) != logits.shape().rows())
    throw std::invalid_argument("label count mismatch");
  return cross_entropy(logits, Tensor<T>(kernels::Cpu<T>::class_targets(
                                   labels, logits.shape().cols())));
}
template <class T>
Tensor<T> bce_with_logits(const Tensor<T> &a, const Tensor<T> &b) {
  return fused_loss(a, b, kernels::Loss::BCEWithLogits);
}
} // namespace kittenlearn
