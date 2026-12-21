#include <algorithm>
#include <kittenlearn/classical/knn.hpp>
#include <kittenlearn/detail/distance.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <numeric>
#include <vector>
namespace kittenlearn::classical {
namespace {
template <class T>
std::vector<std::vector<Eigen::Index>>
neighbors(const Eigen::Ref<const MatRM<T>> &X, const MatRM<T> &train,
          Eigen::Index k) {
  auto distances = detail::nan_squared_euclidean_distances(X, train);
  std::vector<std::vector<Eigen::Index>> result(
      static_cast<std::size_t>(X.rows()));
  for (Eigen::Index row = 0; row < X.rows(); ++row) {
    auto &indices = result[static_cast<std::size_t>(row)];
    indices.resize(static_cast<std::size_t>(train.rows()));
    std::iota(indices.begin(), indices.end(), Eigen::Index{0});
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                      [&](auto a, auto b) {
                        return distances(row, a) == distances(row, b)
                                   ? a < b
                                   : distances(row, a) < distances(row, b);
                      });
    indices.resize(static_cast<std::size_t>(k));
  }
  return result;
}
} // namespace

template <class T>
KNNClassifier<T>::KNNClassifier(Eigen::Index n_neighbors) : k_(n_neighbors) {
  if (k_ <= 0)
    throw std::invalid_argument("n_neighbors must be positive");
}
template <class T>
KNNClassifier<T> &KNNClassifier<T>::fit(Input X,
                                        const Eigen::Ref<const Labels> &y,
                                        int n_classes) {
  detail::validate_features_with_nan(X);
  detail::validate_labels(X.rows(), y, n_classes);
  set_state({X, y, n_classes});
  return *this;
}
template <class T> MatRM<T> KNNClassifier<T>::predict_proba(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.X.cols(), true);
  auto indices = neighbors<T>(X, s.X, k_);
  MatRM<T> out = MatRM<T>::Zero(X.rows(), s.n_classes);
  for (Eigen::Index row = 0; row < X.rows(); ++row)
    for (auto index : indices[static_cast<std::size_t>(row)])
      out(row, s.y(index)) += T(1) / static_cast<T>(k_);
  return out;
}
template <class T> Labels KNNClassifier<T>::predict(Input X) const {
  auto p = predict_proba(X);
  Labels result(X.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    Eigen::Index label;
    p.row(i).maxCoeff(&label);
    result(i) = static_cast<std::int32_t>(label);
  }
  return result;
}
template <class T>
const typename KNNClassifier<T>::State &KNNClassifier<T>::state() const {
  if (!state_)
    throw std::logic_error("KNNClassifier must be fitted");
  return *state_;
}
template <class T> void KNNClassifier<T>::set_state(State s) {
  detail::validate_features_with_nan(s.X);
  detail::validate_labels(s.X.rows(), s.y, s.n_classes);
  if (k_ > s.X.rows())
    throw std::invalid_argument("n_neighbors exceeds training samples");
  state_ = std::move(s);
}

template <class T>
KNNRegressor<T>::KNNRegressor(Eigen::Index n_neighbors) : k_(n_neighbors) {
  if (k_ <= 0)
    throw std::invalid_argument("n_neighbors must be positive");
}
template <class T> KNNRegressor<T> &KNNRegressor<T>::fit(Input X, Input y) {
  detail::validate_features_with_nan(X);
  detail::validate_features(y, "y");
  if (X.rows() != y.rows())
    throw std::invalid_argument("X and y must have the same number of samples");
  set_state({X, y});
  return *this;
}
template <class T> MatRM<T> KNNRegressor<T>::predict(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.X.cols(), true);
  auto indices = neighbors<T>(X, s.X, k_);
  MatRM<T> out = MatRM<T>::Zero(X.rows(), s.y.cols());
  for (Eigen::Index row = 0; row < X.rows(); ++row)
    for (auto index : indices[static_cast<std::size_t>(row)])
      out.row(row) += s.y.row(index) / static_cast<T>(k_);
  return out;
}
template <class T>
const typename KNNRegressor<T>::State &KNNRegressor<T>::state() const {
  if (!state_)
    throw std::logic_error("KNNRegressor must be fitted");
  return *state_;
}
template <class T> void KNNRegressor<T>::set_state(State s) {
  detail::validate_features_with_nan(s.X);
  detail::validate_features(s.y, "y");
  if (s.X.rows() != s.y.rows())
    throw std::invalid_argument("X and y must have the same number of samples");
  if (k_ > s.X.rows())
    throw std::invalid_argument("n_neighbors exceeds training samples");
  state_ = std::move(s);
}

template class KNNClassifier<float>;
template class KNNClassifier<double>;
template class KNNRegressor<float>;
template class KNNRegressor<double>;
} // namespace kittenlearn::classical
