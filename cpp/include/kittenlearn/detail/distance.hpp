#pragma once
#include <cmath>
#include <kittenlearn/core/types.hpp>
#include <limits>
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
// Squared differences over the coordinates present in both rows, scaled by
// n_features / n_present so that distances with gaps stay comparable. A pair
// with no shared coordinate is infinitely far apart.
template <class A, class B>
MatRM<double> nan_squared_euclidean_distances(const Eigen::MatrixBase<A> &X,
                                              const Eigen::MatrixBase<B> &Y) {
  if (X.cols() != Y.cols())
    throw std::invalid_argument("distance feature counts must match");
  MatRM<double> distances(X.rows(), Y.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    for (Eigen::Index j = 0; j < Y.rows(); ++j) {
      double sum = 0;
      Eigen::Index present = 0;
      for (Eigen::Index k = 0; k < X.cols(); ++k) {
        const double difference =
            static_cast<double>(X(i, k)) - static_cast<double>(Y(j, k));
        if (std::isnan(difference))
          continue;
        sum += difference * difference;
        ++present;
      }
      distances(i, j) = present == 0 ? std::numeric_limits<double>::infinity()
                                     : sum * static_cast<double>(X.cols()) /
                                           static_cast<double>(present);
    }
  return distances;
}
} // namespace kittenlearn::detail
