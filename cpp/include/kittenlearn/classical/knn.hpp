#pragma once
#include <algorithm>
#include <kittenlearn/detail/distance.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <numeric>
#include <optional>
#include <vector>
namespace kittenlearn::classical {
namespace detail_knn {
template <class T>
std::vector<std::vector<Eigen::Index>>
neighbors(const Eigen::Ref<const MatRM<T>> &X, const MatRM<T> &train,
          Eigen::Index k) {
  auto distances = detail::squared_euclidean_distances(X, train);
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
} // namespace detail_knn
template <class T = float> class KNNClassifier {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> X;
    Labels y;
    int n_classes = 0;
  };
  explicit KNNClassifier(Eigen::Index n_neighbors = 5) : k_(n_neighbors) {
    if (k_ <= 0)
      throw std::invalid_argument("n_neighbors must be positive");
  }
  KNNClassifier &fit(Input X, const Eigen::Ref<const Labels> &y,
                     int n_classes) {
    detail::validate_features(X);
    detail::validate_labels(X.rows(), y, n_classes);
    set_state({X, y, n_classes});
    return *this;
  }
  MatRM<T> predict_proba(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.X.cols());
    auto indices = detail_knn::neighbors<T>(X, s.X, k_);
    MatRM<T> out = MatRM<T>::Zero(X.rows(), s.n_classes);
    for (Eigen::Index row = 0; row < X.rows(); ++row)
      for (auto index : indices[static_cast<std::size_t>(row)])
        out(row, s.y(index)) += T(1) / static_cast<T>(k_);
    return out;
  }
  Labels predict(Input X) const {
    auto p = predict_proba(X);
    Labels result(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
      Eigen::Index label;
      p.row(i).maxCoeff(&label);
      result(i) = static_cast<std::int32_t>(label);
    }
    return result;
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  Eigen::Index n_neighbors() const noexcept { return k_; }
  const State &state() const {
    if (!state_)
      throw std::logic_error("KNNClassifier must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_features(s.X);
    detail::validate_labels(s.X.rows(), s.y, s.n_classes);
    if (k_ > s.X.rows())
      throw std::invalid_argument("n_neighbors exceeds training samples");
    state_ = std::move(s);
  }

private:
  Eigen::Index k_;
  std::optional<State> state_;
};
template <class T = float> class KNNRegressor {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> X, y;
  };
  explicit KNNRegressor(Eigen::Index n_neighbors = 5) : k_(n_neighbors) {
    if (k_ <= 0)
      throw std::invalid_argument("n_neighbors must be positive");
  }
  KNNRegressor &fit(Input X, Input y) {
    detail::validate_supervised(X, y);
    set_state({X, y});
    return *this;
  }
  MatRM<T> predict(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.X.cols());
    auto indices = detail_knn::neighbors<T>(X, s.X, k_);
    MatRM<T> out = MatRM<T>::Zero(X.rows(), s.y.cols());
    for (Eigen::Index row = 0; row < X.rows(); ++row)
      for (auto index : indices[static_cast<std::size_t>(row)])
        out.row(row) += s.y.row(index) / static_cast<T>(k_);
    return out;
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  Eigen::Index n_neighbors() const noexcept { return k_; }
  const State &state() const {
    if (!state_)
      throw std::logic_error("KNNRegressor must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_supervised(s.X, s.y);
    if (k_ > s.X.rows())
      throw std::invalid_argument("n_neighbors exceeds training samples");
    state_ = std::move(s);
  }

private:
  Eigen::Index k_;
  std::optional<State> state_;
};
extern template class KNNClassifier<float>;
extern template class KNNClassifier<double>;
extern template class KNNRegressor<float>;
extern template class KNNRegressor<double>;
} // namespace kittenlearn::classical
