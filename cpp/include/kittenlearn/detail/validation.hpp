#pragma once
#include <cmath>
#include <kittenlearn/core/types.hpp>
#include <stdexcept>
#include <string>
namespace kittenlearn::detail {
template <class Derived>
void validate_features(const Eigen::MatrixBase<Derived> &X,
                       const char *name = "X") {
  if (X.rows() == 0 || X.cols() == 0)
    throw std::invalid_argument(std::string(name) + " must not be empty");
  if (!X.allFinite())
    throw std::invalid_argument(std::string(name) +
                                " must contain only finite values");
}
// Missing values are NaN; infinity is still rejected.
template <class Derived>
void validate_features_with_nan(const Eigen::MatrixBase<Derived> &X) {
  if (X.rows() == 0 || X.cols() == 0)
    throw std::invalid_argument("X must not be empty");
  if (X.array().isInf().any())
    throw std::invalid_argument("X must not contain infinity");
}
template <class Derived>
void validate_feature_count(const Eigen::MatrixBase<Derived> &X,
                            Eigen::Index expected, bool allow_nan = false) {
  if (allow_nan)
    validate_features_with_nan(X);
  else
    validate_features(X);
  if (X.cols() != expected)
    throw std::invalid_argument("X has an unexpected number of features");
}
template <class XType, class YType>
void validate_supervised(const Eigen::MatrixBase<XType> &X,
                         const Eigen::MatrixBase<YType> &y) {
  validate_features(X);
  validate_features(y, "y");
  if (X.rows() != y.rows())
    throw std::invalid_argument("X and y must have the same number of samples");
}
inline void validate_labels(Eigen::Index samples,
                            const Eigen::Ref<const Labels> &y, int n_classes) {
  if (n_classes <= 0 || y.size() != samples || samples == 0)
    throw std::invalid_argument("invalid class count or label count");
  for (Eigen::Index i = 0; i < y.size(); ++i)
    if (y(i) < 0 || y(i) >= n_classes)
      throw std::invalid_argument(
          "labels must be int32 class indices in [0, n_classes)");
}
} // namespace kittenlearn::detail
