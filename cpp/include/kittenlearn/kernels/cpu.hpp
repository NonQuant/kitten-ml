#pragma once
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/core/shape.hpp>
#include <kittenlearn/core/storage.hpp>

namespace kittenlearn::kernels {
template <class T> struct Array {
  Storage<T> storage;
  Shape shape;
  explicit Array(Shape s) : storage(s.size()), shape(std::move(s)) {}
  Array(Storage<T> data, Shape s)
      : storage(std::move(data)), shape(std::move(s)) {
    if (storage.size() != shape.size())
      throw std::invalid_argument("buffer shape mismatch");
  }
};
template <class T> Eigen::Map<MatRM<T>> map(Array<T> &a) {
  a.shape.require_matrix();
  if (a.shape.rows() >
          static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) ||
      a.shape.cols() >
          static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()))
    throw std::overflow_error("matrix dimensions exceed Eigen index range");
  return {a.storage.data(), static_cast<Eigen::Index>(a.shape.rows()),
          static_cast<Eigen::Index>(a.shape.cols())};
}
template <class T> Eigen::Map<const MatRM<T>> map(const Array<T> &a) {
  a.shape.require_matrix();
  if (a.shape.rows() >
          static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) ||
      a.shape.cols() >
          static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()))
    throw std::overflow_error("matrix dimensions exceed Eigen index range");
  return {a.storage.data(), static_cast<Eigen::Index>(a.shape.rows()),
          static_cast<Eigen::Index>(a.shape.cols())};
}
enum class Loss { MSE, CrossEntropy, BCEWithLogits };
template <class T> struct LossResult {
  Array<T> value, left_grad, right_grad;
};
enum class Binary { Add, Sub, Mul, Div };
enum class Unary { Relu, Sigmoid, Log, Exp, Tanh, Pow, Neg };
template <class T> class Cpu {
public:
  static Array<T> filled(Shape shape, T value);
  static Array<T> copy(const Array<T> &a);
  static void accumulate(Array<T> &to, const Array<T> &from);
  static Array<T> binary(const Array<T> &a, const Array<T> &b, Binary op);
  static Array<T> binary_grad(const Array<T> &g, const Array<T> &a,
                              const Array<T> &b, Binary op, bool left);
  static Array<T> unary(const Array<T> &a, Unary op, T exponent = T(1));
  static Array<T> unary_grad(const Array<T> &g, const Array<T> &a,
                             const Array<T> &out, Unary op, T exponent = T(1));
  static Array<T> matmul(const Array<T> &a, const Array<T> &b);
  static Array<T> transpose(const Array<T> &a);
  static Array<T> sum(const Array<T> &a, int axis);
  static Array<T> expand(const Array<T> &a, Shape shape);
  static Array<T> scale(const Array<T> &a, T scale);
  static Array<T> softmax(const Array<T> &a, int axis, bool logarithmic);
  static Array<T> softmax_grad(const Array<T> &g, const Array<T> &out, int axis,
                               bool logarithmic);
  static LossResult<T> loss(const Array<T> &a, const Array<T> &b, Loss kind);
  static Array<T> class_targets(const Labels &labels, std::size_t classes);
  static void sgd(Array<T> &parameter, const Array<T> &grad, T learning_rate);
  static void sgd_step(Array<T> &parameter, const Array<T> &gradient,
                       Array<T> &velocity, T rate, T momentum, T decay);
  static void adam_step(Array<T> &parameter, const Array<T> &gradient,
                        Array<T> &first, Array<T> &second, std::uint64_t step,
                        T rate, T beta1, T beta2, T epsilon, T decay);
  static T item(const Array<T> &a);
  static bool finite(const Array<T> &a);
  static Array<T> random_normal(Shape shape, T stddev, Random &rng);
};
extern template class Cpu<float>;
extern template class Cpu<double>;
} // namespace kittenlearn::kernels
