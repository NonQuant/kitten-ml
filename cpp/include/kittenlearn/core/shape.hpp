#pragma once
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kittenlearn {
class Shape {
public:
  Shape() = default;
  Shape(std::initializer_list<std::size_t> dims)
      : Shape(std::vector<std::size_t>(dims)) {}
  explicit Shape(std::vector<std::size_t> dims) : dims_(std::move(dims)) {
    // Validate products even for shapes whose total size is zero.
    std::size_t stride = 1;
    strides_.resize(dims_.size());
    for (std::size_t i = dims_.size(); i-- > 0;) {
      strides_[i] = stride;
      if (dims_[i] &&
          stride > std::numeric_limits<std::size_t>::max() / dims_[i])
        throw std::overflow_error("shape is too large");
      stride *= dims_[i];
    }
    size_ = stride;
  }
  const auto &dims() const noexcept { return dims_; }
  const auto &strides() const noexcept { return strides_; }
  std::size_t ndim() const noexcept { return dims_.size(); }
  std::size_t size() const noexcept { return size_; }
  std::size_t operator[](std::size_t i) const { return dims_.at(i); }
  bool operator==(const Shape &other) const { return dims_ == other.dims_; }
  bool operator!=(const Shape &other) const { return !(*this == other); }
  void require_matrix() const {
    if (ndim() > 2)
      throw std::invalid_argument("operation supports at most 2 dimensions");
  }
  std::size_t rows() const {
    require_matrix();
    return ndim() == 0 ? 1 : dims_[0];
  }
  std::size_t cols() const {
    require_matrix();
    return ndim() < 2 ? 1 : dims_[1];
  }

private:
  std::vector<std::size_t> dims_, strides_;
  std::size_t size_ = 1;
};
inline Shape broadcast_shape(const Shape &a, const Shape &b) {
  a.require_matrix();
  b.require_matrix();
  auto dim = [](std::size_t x, std::size_t y) {
    if (x == y)
      return x;
    if (x == 1)
      return y;
    if (y == 1)
      return x;
    throw std::invalid_argument("incompatible broadcast shapes");
  };
  return {dim(a.rows(), b.rows()), dim(a.cols(), b.cols())};
}
} // namespace kittenlearn
