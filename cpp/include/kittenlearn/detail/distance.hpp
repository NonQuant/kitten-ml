#pragma once
#include <kittenlearn/core/types.hpp>
#include <stdexcept>
namespace kittenlearn::detail {
template <class A, class B>
MatRM<double> squared_euclidean_distances(const Eigen::MatrixBase<A> &X,
                                          const Eigen::MatrixBase<B> &Y) {
  if (X.cols() != Y.cols())
    throw std::invalid_argument("distance feature counts must match");
  MatRM<double> distances(X.rows(), Y.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    for (Eigen::Index j = 0; j < Y.rows(); ++j)
      distances(i, j) =
          (X.row(i).template cast<double>() - Y.row(j).template cast<double>())
              .squaredNorm();
  return distances;
}
} // namespace kittenlearn::detail
