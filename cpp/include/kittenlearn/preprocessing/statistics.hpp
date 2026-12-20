#pragma once
#include <kittenlearn/core/types.hpp>
namespace kittenlearn::preprocessing {
// Every statistic skips NaN and is NaN for a column without any value.
// Sums run in double so that float32 input keeps its precision.
template <class T> struct ColumnStatistics {
  using Input = Eigen::Ref<const MatRM<T>>;
  static Eigen::RowVectorXd mean(Input X);
  static Eigen::RowVectorXd std(Input X);
  static Eigen::RowVectorXd min(Input X);
  static Eigen::RowVectorXd max(Input X);
  static Eigen::RowVectorXd median(Input X);
  // Ties go to the smallest value, as in scikit-learn.
  static Eigen::RowVectorXd most_frequent(Input X);
  // (X - shift) / scale per column; NaN stays NaN.
  static MatRM<T> scale_columns(Input X, const Eigen::RowVectorXd &shift,
                                const Eigen::RowVectorXd &scale);
  static MatRM<T> fill_nan(Input X, const Eigen::RowVectorXd &values);
};
extern template struct ColumnStatistics<float>;
extern template struct ColumnStatistics<double>;
} // namespace kittenlearn::preprocessing
