#pragma once
#include <atomic>
#include <functional>
#include <kittenlearn/autograd/grad_mode.hpp>
#include <kittenlearn/kernels/cpu.hpp>
#include <optional>
#include <unordered_set>

namespace kittenlearn {
template <class T> class Tensor;
template <class T> class TensorImpl {
public:
  inline static std::atomic<std::size_t> live_count{0};
  ~TensorImpl() { --live_count; }
  TensorImpl(const TensorImpl &) = delete;
  TensorImpl &operator=(const TensorImpl &) = delete;

private:
  friend class Tensor<T>;
  struct Node {
    std::vector<std::shared_ptr<TensorImpl>> parents;
    std::function<void(const kernels::Array<T> &)> backward;
  };
  TensorImpl(kernels::Array<T> data, bool requires_grad)
      : data_(std::move(data)), requires_grad_(requires_grad) {
    ++live_count;
  }
  kernels::Array<T> data_;
  std::optional<kernels::Array<T>> grad_;
  bool requires_grad_;
  std::unique_ptr<Node> node_;
};

template <class T = float> class Tensor {
public:
  using Scalar = T;
  using Array = kernels::Array<T>;
  Tensor() = default;
  explicit Tensor(Shape shape, bool requires_grad = false, T value = T(0))
      : Tensor(kernels::Cpu<T>::filled(std::move(shape), value),
               requires_grad) {}
  explicit Tensor(Array data, bool requires_grad = false)
      : impl_(new TensorImpl<T>(std::move(data), requires_grad)) {}
  template <class Derived>
  explicit Tensor(const Eigen::DenseBase<Derived> &data,
                  bool requires_grad = false)
      : Tensor(Shape{static_cast<std::size_t>(data.rows()),
                     static_cast<std::size_t>(data.cols())},
               requires_grad) {
    eigen() = data.derived().matrix().template cast<T>();
  }
  explicit operator bool() const noexcept { return static_cast<bool>(impl_); }
  bool same_as(const Tensor &other) const noexcept {
    return impl_ == other.impl_;
  }
  const Shape &shape() const { return buffer().shape; }
  Dtype dtype() const { return dtype_of<T>(); }
  Device device() const { return buffer().storage.device(); }
  bool requires_grad() const {
    require_defined();
    return impl_->requires_grad_;
  }
  bool is_leaf() const {
    require_defined();
    return !impl_->node_;
  }
  bool has_grad() const {
    require_defined();
    return impl_->grad_.has_value();
  }
  auto eigen() {
    require_defined();
    return kernels::map(impl_->data_);
  }
  auto eigen() const { return kernels::map(buffer()); }
  auto grad() const { return kernels::map(grad_buffer()); }
  auto grad_eigen() {
    require_defined();
    if (!requires_grad())
      throw std::logic_error("tensor does not require gradients");
    if (!has_grad())
      impl_->grad_ = kernels::Cpu<T>::filled(shape(), T(0));
    return kernels::map(*impl_->grad_);
  }
  Array &mutable_buffer() {
    require_defined();
    return impl_->data_;
  }
  const Array &buffer() const {
    require_defined();
    return impl_->data_;
  }
  const Array &grad_buffer() const {
    require_defined();
    if (!has_grad())
      throw std::logic_error("gradient is not allocated");
    return *impl_->grad_;
  }
  void accumulate(const Array &g) const {
    if (!requires_grad())
      return;
    if (g.shape != shape())
      throw std::invalid_argument("gradient shape mismatch");
    if (!has_grad())
      impl_->grad_ = kernels::Cpu<T>::copy(g);
    else
      kernels::Cpu<T>::accumulate(*impl_->grad_, g);
  }
  void zero_grad(bool set_to_none = true) const {
    require_defined();
    if (set_to_none)
      impl_->grad_.reset();
    else if (has_grad())
      impl_->grad_ = kernels::Cpu<T>::filled(shape(), T(0));
  }
  Tensor detach() const { return Tensor(buffer(), false); }
  T item() const { return kernels::Cpu<T>::item(buffer()); }
  bool all_finite() const { return kernels::Cpu<T>::finite(buffer()); }
  static Tensor operation(Array data, const std::vector<Tensor> &inputs,
                          std::function<void(const Array &)> backward) {
    bool track = false;
    for (const auto &input : inputs)
      track = track || input.requires_grad();
    Tensor out(std::move(data), grad_enabled && track);
    if (out.requires_grad()) {
      out.impl_->node_ = std::make_unique<typename TensorImpl<T>::Node>();
      for (const auto &input : inputs)
        if (input.requires_grad())
          out.impl_->node_->parents.push_back(input.impl_);
      out.impl_->node_->backward = std::move(backward);
    }
    return out;
  }
  void backward() const {
    backward(Tensor(kernels::Cpu<T>::filled(shape(), T(1))));
  }
  void backward(const Tensor &seed) const {
    if (!requires_grad())
      throw std::logic_error("tensor does not require gradients");
    if (seed.shape() != shape())
      throw std::invalid_argument("backward seed shape mismatch");
    std::vector<std::shared_ptr<TensorImpl<T>>> order;
    std::unordered_set<TensorImpl<T> *> seen;
    std::vector<std::pair<std::shared_ptr<TensorImpl<T>>, bool>> stack{
        {impl_, false}};
    while (!stack.empty()) {
      auto [node, expanded] = stack.back();
      stack.pop_back();
      if (expanded) {
        order.push_back(node);
        continue;
      }
      if (!seen.insert(node.get()).second)
        continue;
      stack.emplace_back(node, true);
      if (node->node_)
        for (const auto &parent : node->node_->parents)
          stack.emplace_back(parent, false);
    }
    // Each traversal starts fresh internally; leaves accumulate between calls.
    for (const auto &node : order)
      if (node->node_)
        node->grad_.reset();
    accumulate(seed.buffer());
    for (auto it = order.rbegin(); it != order.rend(); ++it)
      if ((*it)->node_ && (*it)->grad_)
        (*it)->node_->backward(*(*it)->grad_);
  }

private:
  void require_defined() const {
    if (!impl_)
      throw std::logic_error("undefined tensor");
  }
  std::shared_ptr<TensorImpl<T>> impl_;
};
extern template class Tensor<float>;
extern template class Tensor<double>;
} // namespace kittenlearn
