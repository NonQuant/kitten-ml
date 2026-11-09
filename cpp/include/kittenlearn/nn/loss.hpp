#pragma once
#include <kittenlearn/ops.hpp>
namespace kittenlearn::nn {
template <class T = float> class MSELoss {
public:
  Tensor<T> forward(const Tensor<T> &a, const Tensor<T> &b) const {
    return mse_loss(a, b);
  }
  Tensor<T> operator()(const Tensor<T> &a, const Tensor<T> &b) const {
    return forward(a, b);
  }
};
template <class T = float> class CrossEntropyLoss {
public:
  Tensor<T> forward(const Tensor<T> &a, const Tensor<T> &b) const {
    return cross_entropy(a, b);
  }
  Tensor<T> forward(const Tensor<T> &a, const Labels &b) const {
    return cross_entropy(a, b);
  }
  template <class Target>
  Tensor<T> operator()(const Tensor<T> &a, const Target &b) const {
    return forward(a, b);
  }
};
template <class T = float> class BCEWithLogitsLoss {
public:
  Tensor<T> forward(const Tensor<T> &a, const Tensor<T> &b) const {
    return bce_with_logits(a, b);
  }
  Tensor<T> operator()(const Tensor<T> &a, const Tensor<T> &b) const {
    return forward(a, b);
  }
};
} // namespace kittenlearn::nn
