#include <algorithm>
#include <cmath>
#include <cstring>
#include <kittenlearn/kernels/cpu.hpp>

namespace kittenlearn::kernels {
template <class T> Array<T> Cpu<T>::filled(Shape shape, T value) {
  Array<T> out(std::move(shape));
  std::fill_n(out.storage.data(), out.storage.size(), value);
  return out;
}
template <class T> Array<T> Cpu<T>::copy(const Array<T> &a) {
  Array<T> out(a.shape);
  if (a.storage.size())
    std::memcpy(out.storage.data(), a.storage.data(),
                a.storage.size() * sizeof(T));
  return out;
}
template <class T> void Cpu<T>::accumulate(Array<T> &to, const Array<T> &from) {
  if (to.shape != from.shape)
    throw std::invalid_argument("gradient shape mismatch");
  for (std::size_t i = 0; i < to.shape.size(); ++i)
    to.storage.data()[i] += from.storage.data()[i];
}
template <class T>
Array<T> Cpu<T>::binary(const Array<T> &a, const Array<T> &b, Binary op) {
  Array<T> out(broadcast_shape(a.shape, b.shape));
  auto x = map(a), y = map(b);
  auto z = map(out);
  for (Eigen::Index i = 0; i < z.rows(); ++i)
    for (Eigen::Index j = 0; j < z.cols(); ++j) {
      T u = x(x.rows() == 1 ? 0 : i, x.cols() == 1 ? 0 : j),
        v = y(y.rows() == 1 ? 0 : i, y.cols() == 1 ? 0 : j);
      switch (op) {
      case Binary::Add:
        z(i, j) = u + v;
        break;
      case Binary::Sub:
        z(i, j) = u - v;
        break;
      case Binary::Mul:
        z(i, j) = u * v;
        break;
      case Binary::Div:
        z(i, j) = u / v;
        break;
      }
    }
  return out;
}
template <class T>
Array<T> Cpu<T>::binary_grad(const Array<T> &g, const Array<T> &a,
                             const Array<T> &b, Binary op, bool left) {
  Array<T> out = filled(left ? a.shape : b.shape, T(0));
  auto x = map(a), y = map(b), up = map(g);
  auto z = map(out);
  for (Eigen::Index i = 0; i < up.rows(); ++i)
    for (Eigen::Index j = 0; j < up.cols(); ++j) {
      T u = x(x.rows() == 1 ? 0 : i, x.cols() == 1 ? 0 : j),
        v = y(y.rows() == 1 ? 0 : i, y.cols() == 1 ? 0 : j), d = T(1);
      switch (op) {
      case Binary::Add:
        break;
      case Binary::Sub:
        d = left ? T(1) : T(-1);
        break;
      case Binary::Mul:
        d = left ? v : u;
        break;
      case Binary::Div:
        d = left ? T(1) / v : -u / (v * v);
        break;
      }
      z(z.rows() == 1 ? 0 : i, z.cols() == 1 ? 0 : j) += up(i, j) * d;
    }
  return out;
}
template <class T>
Array<T> Cpu<T>::unary(const Array<T> &a, Unary op, T exponent) {
  a.shape.require_matrix();
  Array<T> out(a.shape);
  for (std::size_t i = 0; i < a.shape.size(); ++i) {
    T x = a.storage.data()[i], y = T(0);
    switch (op) {
    case Unary::Relu:
      y = std::max(T(0), x);
      break;
    case Unary::Sigmoid: {
      T e = std::exp(-std::abs(x));
      y = x >= 0 ? T(1) / (T(1) + e) : e / (T(1) + e);
      break;
    }
    case Unary::Log:
      y = std::log(std::max(x, std::numeric_limits<T>::epsilon()));
      break;
    case Unary::Exp:
      y = std::exp(x);
      break;
    case Unary::Tanh:
      y = std::tanh(x);
      break;
    case Unary::Pow:
      y = std::pow(x, exponent);
      break;
    case Unary::Neg:
      y = -x;
      break;
    }
    out.storage.data()[i] = y;
  }
  return out;
}
template <class T>
Array<T> Cpu<T>::unary_grad(const Array<T> &g, const Array<T> &a,
                            const Array<T> &out, Unary op, T exponent) {
  Array<T> result(a.shape);
  for (std::size_t i = 0; i < a.shape.size(); ++i) {
    T x = a.storage.data()[i], y = out.storage.data()[i], d = T(0);
    switch (op) {
    case Unary::Relu:
      d = x > 0 ? T(1) : T(0);
      break;
    case Unary::Sigmoid:
      d = y * (T(1) - y);
      break;
    case Unary::Log:
      d = x > std::numeric_limits<T>::epsilon() ? T(1) / x : T(0);
      break;
    case Unary::Exp:
      d = y;
      break;
    case Unary::Tanh:
      d = T(1) - y * y;
      break;
    case Unary::Pow:
      d = exponent == 0 ? T(0) : exponent * std::pow(x, exponent - T(1));
      break;
    case Unary::Neg:
      d = T(-1);
      break;
    }
    result.storage.data()[i] = g.storage.data()[i] * d;
  }
  return result;
}
template <class T>
Array<T> Cpu<T>::matmul(const Array<T> &a, const Array<T> &b) {
  if (a.shape.cols() != b.shape.rows())
    throw std::invalid_argument("incompatible matmul shapes");
  Array<T> out({a.shape.rows(), b.shape.cols()});
  map(out).noalias() = map(a) * map(b);
  return out;
}
template <class T> Array<T> Cpu<T>::transpose(const Array<T> &a) {
  Array<T> out({a.shape.cols(), a.shape.rows()});
  map(out) = map(a).transpose();
  return out;
}
template <class T> Array<T> Cpu<T>::sum(const Array<T> &a, int axis) {
  a.shape.require_matrix();
  if (axis < -1 || axis > 1)
    throw std::invalid_argument("axis must be -1, 0 or 1");
  Array<T> out({axis == 0 || axis == -1 ? 1 : a.shape.rows(),
                axis == 1 || axis == -1 ? 1 : a.shape.cols()});
  if (axis == -1)
    map(out)(0, 0) = map(a).sum();
  else if (axis == 0)
    map(out) = map(a).colwise().sum();
  else
    map(out) = map(a).rowwise().sum();
  return out;
}
template <class T> Array<T> Cpu<T>::expand(const Array<T> &a, Shape shape) {
  if (broadcast_shape(a.shape, shape) != Shape{shape.rows(), shape.cols()})
    throw std::invalid_argument("cannot expand gradient");
  auto out = filled(shape, T(0));
  auto z = map(out);
  auto x = map(a);
  for (Eigen::Index i = 0; i < z.rows(); ++i)
    for (Eigen::Index j = 0; j < z.cols(); ++j)
      z(i, j) = x(x.rows() == 1 ? 0 : i, x.cols() == 1 ? 0 : j);
  return out;
}
template <class T> Array<T> Cpu<T>::scale(const Array<T> &a, T value) {
  auto out = copy(a);
  for (std::size_t i = 0; i < a.shape.size(); ++i)
    out.storage.data()[i] *= value;
  return out;
}
template <class T>
Array<T> Cpu<T>::softmax(const Array<T> &a, int axis, bool logarithmic) {
  a.shape.require_matrix();
  if (axis != 0 && axis != 1)
    throw std::invalid_argument("axis must be 0 or 1");
  if (a.shape.size() == 0)
    throw std::invalid_argument("softmax input must not be empty");
  Array<T> out(a.shape);
  auto x = map(a);
  auto y = map(out);
  const auto groups = axis == 1 ? x.rows() : x.cols(),
             n = axis == 1 ? x.cols() : x.rows();
  for (Eigen::Index k = 0; k < groups; ++k) {
    T maximum = -std::numeric_limits<T>::infinity();
    for (Eigen::Index j = 0; j < n; ++j)
      maximum = std::max(maximum, axis == 1 ? x(k, j) : x(j, k));
    T total = 0;
    for (Eigen::Index j = 0; j < n; ++j)
      total += std::exp((axis == 1 ? x(k, j) : x(j, k)) - maximum);
    for (Eigen::Index j = 0; j < n; ++j) {
      T v = (axis == 1 ? x(k, j) : x(j, k)) - maximum - std::log(total);
      (axis == 1 ? y(k, j) : y(j, k)) = logarithmic ? v : std::exp(v);
    }
  }
  return out;
}
template <class T>
Array<T> Cpu<T>::softmax_grad(const Array<T> &g, const Array<T> &out, int axis,
                              bool logarithmic) {
  Array<T> result(out.shape);
  auto up = map(g), y = map(out);
  auto z = map(result);
  const auto groups = axis == 1 ? y.rows() : y.cols(),
             n = axis == 1 ? y.cols() : y.rows();
  for (Eigen::Index k = 0; k < groups; ++k) {
    T total = 0;
    for (Eigen::Index j = 0; j < n; ++j)
      total += (axis == 1 ? up(k, j) : up(j, k)) *
               (logarithmic ? T(1) : (axis == 1 ? y(k, j) : y(j, k)));
    for (Eigen::Index j = 0; j < n; ++j) {
      T v = axis == 1 ? y(k, j) : y(j, k), u = axis == 1 ? up(k, j) : up(j, k);
      (axis == 1 ? z(k, j) : z(j, k)) =
          logarithmic ? u - std::exp(v) * total : v * (u - total);
    }
  }
  return result;
}
template <class T> T Cpu<T>::item(const Array<T> &a) {
  if (a.shape.size() != 1)
    throw std::invalid_argument("item requires exactly one element");
  return a.storage.data()[0];
}
template <class T> bool Cpu<T>::finite(const Array<T> &a) {
  for (std::size_t i = 0; i < a.shape.size(); ++i)
    if (!std::isfinite(a.storage.data()[i]))
      return false;
  return true;
}
template <class T>
Array<T> Cpu<T>::random_normal(Shape shape, T stddev, Random &rng) {
  if (!std::isfinite(stddev) || stddev <= 0)
    throw std::invalid_argument("standard deviation must be positive");
  Array<T> result(shape);
  std::normal_distribution<T> dist(0, stddev);
  for (std::size_t i = 0; i < shape.size(); ++i)
    result.storage.data()[i] = dist(rng.engine());
  return result;
}
template <class T>
Array<T> Cpu<T>::class_targets(const Labels &labels, std::size_t classes) {
  if (classes == 0 || labels.size() == 0)
    throw std::invalid_argument("class targets must not be empty");
  auto out = filled({static_cast<std::size_t>(labels.size()), classes}, T(0));
  for (Eigen::Index i = 0; i < labels.size(); ++i) {
    if (labels(i) < 0 || static_cast<std::size_t>(labels(i)) >= classes)
      throw std::invalid_argument("class index out of range");
    map(out)(i, labels(i)) = T(1);
  }
  return out;
}
template <class T>
LossResult<T> Cpu<T>::loss(const Array<T> &a, const Array<T> &b, Loss kind) {
  a.shape.require_matrix();
  b.shape.require_matrix();
  if (a.shape != b.shape || a.shape.size() == 0)
    throw std::invalid_argument("loss requires matching nonempty shapes");
  if (!finite(a) || !finite(b))
    throw std::invalid_argument("loss inputs must be finite");
  LossResult<T> result{filled({1, 1}, T(0)), Array<T>(a.shape),
                       Array<T>(b.shape)};
  T total = 0;
  if (kind == Loss::CrossEntropy) {
    auto logp = softmax(a, 1, true);
    auto p = softmax(a, 1, false);
    auto target = map(b);
    auto da = map(result.left_grad), db = map(result.right_grad);
    T count = static_cast<T>(a.shape.rows());
    for (Eigen::Index i = 0; i < target.rows(); ++i) {
      T mass = target.row(i).sum();
      for (Eigen::Index j = 0; j < target.cols(); ++j) {
        if (target(i, j) < 0)
          throw std::invalid_argument(
              "class probabilities must be nonnegative");
        T lp = map(logp)(i, j);
        total -= target(i, j) * lp / count;
        da(i, j) = (map(p)(i, j) * mass - target(i, j)) / count;
        db(i, j) = -lp / count;
      }
    }
  } else {
    T count = static_cast<T>(a.shape.size());
    for (std::size_t i = 0; i < a.shape.size(); ++i) {
      T x = a.storage.data()[i], y = b.storage.data()[i], da, db;
      if (kind == Loss::MSE) {
        total += (x - y) * (x - y) / count;
        da = T(2) * (x - y) / count;
        db = -da;
      } else {
        if (y < 0 || y > 1)
          throw std::invalid_argument("BCE targets must be in [0, 1]");
        total +=
            (std::max(x, T(0)) - x * y + std::log1p(std::exp(-std::abs(x)))) /
            count;
        T e = std::exp(-std::abs(x)),
          sig = x >= 0 ? T(1) / (T(1) + e) : e / (T(1) + e);
        da = (sig - y) / count;
        db = -x / count;
      }
      result.left_grad.storage.data()[i] = da;
      result.right_grad.storage.data()[i] = db;
    }
  }
  result.value.storage.data()[0] = total;
  return result;
}
template <class T>
void Cpu<T>::sgd(Array<T> &parameter, const Array<T> &grad, T rate) {
  if (parameter.shape != grad.shape)
    throw std::invalid_argument("optimizer gradient shape mismatch");
  map(parameter) -= rate * map(grad);
}
template <class T>
void Cpu<T>::sgd_step(Array<T> &parameter, const Array<T> &gradient,
                      Array<T> &velocity, T rate, T momentum, T decay) {
  if (parameter.shape != gradient.shape || parameter.shape != velocity.shape)
    throw std::invalid_argument("optimizer state shape mismatch");
  auto p = map(parameter);
  auto g = map(gradient);
  auto v = map(velocity);
  v = momentum * v + g + decay * p;
  p -= rate * v;
}
template <class T>
void Cpu<T>::adam_step(Array<T> &parameter, const Array<T> &gradient,
                       Array<T> &first, Array<T> &second, std::uint64_t step,
                       T rate, T beta1, T beta2, T epsilon, T decay) {
  if (parameter.shape != gradient.shape || parameter.shape != first.shape ||
      parameter.shape != second.shape || step == 0)
    throw std::invalid_argument("invalid Adam state");
  auto p = map(parameter);
  auto g = map(gradient);
  auto m = map(first);
  auto v = map(second);
  MatRM<T> adjusted = g + decay * p;
  m = beta1 * m + (T(1) - beta1) * adjusted;
  v = beta2 * v + (T(1) - beta2) * adjusted.array().square().matrix();
  const T correction1 = T(1) - std::pow(beta1, static_cast<T>(step)),
          correction2 = T(1) - std::pow(beta2, static_cast<T>(step));
  p.array() -= rate * (m.array() / correction1) /
               ((v.array() / correction2).sqrt() + epsilon);
}
template class Cpu<float>;
template class Cpu<double>;
} // namespace kittenlearn::kernels
