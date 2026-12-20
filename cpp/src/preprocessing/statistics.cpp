#include <algorithm>
#include <cmath>
#include <kittenlearn/preprocessing/statistics.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace kittenlearn::preprocessing {
namespace {
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

template <class T>
std::vector<double> present_values(typename ColumnStatistics<T>::Input X,
                                   Eigen::Index column) {
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(X.rows()));
  for (Eigen::Index row = 0; row < X.rows(); ++row)
    if (!std::isnan(X(row, column)))
      values.push_back(static_cast<double>(X(row, column)));
  return values;
}
template <class T, class Statistic>
Eigen::RowVectorXd per_column(typename ColumnStatistics<T>::Input X,
                              Statistic statistic) {
  Eigen::RowVectorXd result(X.cols());
  for (Eigen::Index column = 0; column < X.cols(); ++column) {
    auto values = present_values<T>(X, column);
    result(column) = values.empty() ? missing : statistic(values);
  }
  return result;
}
double mean_of(const std::vector<double> &values) {
  double sum = 0;
  for (double value : values)
    sum += value;
  return sum / static_cast<double>(values.size());
}
void require_width(Eigen::Index columns, const Eigen::RowVectorXd &values,
                   const char *name) {
  if (values.size() != columns)
    throw std::invalid_argument(std::string(name) +
                                " must have one value per column");
}
} // namespace

template <class T> Eigen::RowVectorXd ColumnStatistics<T>::mean(Input X) {
  return per_column<T>(X, mean_of);
}
template <class T> Eigen::RowVectorXd ColumnStatistics<T>::std(Input X) {
  return per_column<T>(X, [](const std::vector<double> &values) {
    const double mean = mean_of(values);
    double squares = 0;
    for (double value : values)
      squares += (value - mean) * (value - mean);
    return std::sqrt(squares / static_cast<double>(values.size()));
  });
}
template <class T> Eigen::RowVectorXd ColumnStatistics<T>::min(Input X) {
  return per_column<T>(X, [](const std::vector<double> &values) {
    return *std::min_element(values.begin(), values.end());
  });
}
template <class T> Eigen::RowVectorXd ColumnStatistics<T>::max(Input X) {
  return per_column<T>(X, [](const std::vector<double> &values) {
    return *std::max_element(values.begin(), values.end());
  });
}
template <class T> Eigen::RowVectorXd ColumnStatistics<T>::median(Input X) {
  return per_column<T>(X, [](std::vector<double> values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 == 1)
      return *middle;
    return (*middle + *std::max_element(values.begin(), middle)) / 2;
  });
}
template <class T>
Eigen::RowVectorXd ColumnStatistics<T>::most_frequent(Input X) {
  return per_column<T>(X, [](std::vector<double> values) {
    std::sort(values.begin(), values.end());
    double best = values.front();
    std::size_t best_count = 0;
    for (auto run = values.begin(); run != values.end();) {
      const auto end = std::upper_bound(run, values.end(), *run);
      const auto count = static_cast<std::size_t>(end - run);
      if (count > best_count) {
        best = *run;
        best_count = count;
      }
      run = end;
    }
    return best;
  });
}
template <class T>
MatRM<T> ColumnStatistics<T>::scale_columns(Input X,
                                            const Eigen::RowVectorXd &shift,
                                            const Eigen::RowVectorXd &scale) {
  require_width(X.cols(), shift, "shift");
  require_width(X.cols(), scale, "scale");
  return ((X.template cast<double>().rowwise() - shift).array().rowwise() /
          scale.array())
      .matrix()
      .template cast<T>();
}
template <class T>
MatRM<T> ColumnStatistics<T>::fill_nan(Input X,
                                       const Eigen::RowVectorXd &values) {
  require_width(X.cols(), values, "values");
  MatRM<T> result = X;
  for (Eigen::Index row = 0; row < result.rows(); ++row)
    for (Eigen::Index column = 0; column < result.cols(); ++column)
      if (std::isnan(result(row, column)))
        result(row, column) = static_cast<T>(values(column));
  return result;
}

template struct ColumnStatistics<float>;
template struct ColumnStatistics<double>;
} // namespace kittenlearn::preprocessing
