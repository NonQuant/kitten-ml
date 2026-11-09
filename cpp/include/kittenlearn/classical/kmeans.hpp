#pragma once
#include <algorithm>
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/detail/distance.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <limits>
#include <optional>
#include <vector>
namespace kittenlearn::classical {
template <class T = float> class KMeans {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> centroids;
    Labels labels;
    double inertia = 0;
    Eigen::Index n_iterations = 0;
  };
  explicit KMeans(Eigen::Index n_clusters, Eigen::Index max_iterations = 300,
                  double tolerance = 1e-4, std::uint32_t seed = 0,
                  int n_init = 10)
      : k_(n_clusters), max_iterations_(max_iterations), tolerance_(tolerance),
        seed_(seed), n_init_(n_init) {
    if (k_ <= 0 || k_ > std::numeric_limits<std::int32_t>::max() ||
        max_iterations_ <= 0 || !std::isfinite(tolerance_) || tolerance_ < 0 ||
        n_init_ <= 0)
      throw std::invalid_argument("invalid KMeans hyperparameters");
  }
  KMeans &fit(Input X) {
    detail::validate_features(X);
    if (k_ > X.rows())
      throw std::invalid_argument("n_clusters exceeds the sample count");
    Random rng(seed_);
    std::optional<State> best;
    for (int restart = 0; restart < n_init_; ++restart) {
      State current;
      current.centroids = initialize(X, rng);
      for (Eigen::Index iteration = 0; iteration < max_iterations_;
           ++iteration) {
        auto labels = assign(X, current.centroids);
        MatRM<double> updated = MatRM<double>::Zero(k_, X.cols());
        std::vector<Eigen::Index> counts(static_cast<std::size_t>(k_), 0);
        for (Eigen::Index i = 0; i < labels.size(); ++i)
          ++counts[static_cast<std::size_t>(labels(i))];
        for (Eigen::Index i = 0; i < X.rows(); ++i)
          updated.row(labels(i)) +=
              X.row(i).template cast<double>() /
              static_cast<double>(counts[static_cast<std::size_t>(labels(i))]);
        for (Eigen::Index i = 0; i < k_; ++i)
          if (counts[static_cast<std::size_t>(i)] == 0)
            updated.row(i) = current.centroids.row(i).template cast<double>();
        MatRM<T> next = updated.template cast<T>();
        double shift = (next.template cast<double>() -
                        current.centroids.template cast<double>())
                           .rowwise()
                           .norm()
                           .maxCoeff();
        if (!next.allFinite() || !std::isfinite(shift))
          throw std::overflow_error("KMeans update overflow");
        current.centroids = std::move(next);
        current.n_iterations = iteration + 1;
        if (shift <= tolerance_)
          break;
      }
      current.labels = assign(X, current.centroids);
      const auto distances =
          detail::squared_euclidean_distances(X, current.centroids);
      for (Eigen::Index i = 0; i < X.rows(); ++i)
        current.inertia += distances(i, current.labels(i));
      if (!std::isfinite(current.inertia))
        throw std::overflow_error("KMeans inertia overflow");
      if (!best || current.inertia < best->inertia)
        best = std::move(current);
    }
    set_state(std::move(*best));
    return *this;
  }
  Labels predict(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.centroids.cols());
    return assign(X, s.centroids);
  }
  Labels fit_predict(Input X) {
    fit(X);
    return state().labels;
  }
  const MatRM<T> &centroids() const { return state().centroids; }
  const Labels &labels() const { return state().labels; }
  double inertia() const { return state().inertia; }
  Eigen::Index n_iterations() const noexcept {
    return state_ ? state_->n_iterations : 0;
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const {
    if (!state_)
      throw std::logic_error("KMeans must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_features(s.centroids);
    detail::validate_labels(s.labels.size(), s.labels, static_cast<int>(k_));
    if (s.centroids.rows() != k_ || s.labels.size() < k_ ||
        s.n_iterations <= 0 || !std::isfinite(s.inertia) || s.inertia < 0)
      throw std::invalid_argument("invalid KMeans state");
    state_ = std::move(s);
  }

private:
  static Labels assign(Input X, const MatRM<T> &centers) {
    auto distances = detail::squared_euclidean_distances(X, centers);
    if (!distances.allFinite())
      throw std::overflow_error("KMeans squared distances overflow");
    Labels labels(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
      Eigen::Index index;
      distances.row(i).minCoeff(&index);
      labels(i) = static_cast<std::int32_t>(index);
    }
    return labels;
  }
  MatRM<T> initialize(Input X, Random &rng) const {
    MatRM<T> centers(k_, X.cols());
    std::vector<double> nearest(static_cast<std::size_t>(X.rows()),
                                std::numeric_limits<double>::infinity());
    std::vector<bool> chosen(static_cast<std::size_t>(X.rows()), false);
    std::uniform_int_distribution<Eigen::Index> first(0, X.rows() - 1);
    Eigen::Index selected = first(rng.engine());
    for (Eigen::Index cluster = 0; cluster < k_; ++cluster) {
      centers.row(cluster) = X.row(selected);
      chosen[static_cast<std::size_t>(selected)] = true;
      for (Eigen::Index i = 0; i < X.rows(); ++i) {
        double distance = (X.row(i).template cast<double>() -
                           X.row(selected).template cast<double>())
                              .squaredNorm();
        if (!std::isfinite(distance))
          throw std::overflow_error("KMeans initialization distances overflow");
        nearest[static_cast<std::size_t>(i)] =
            std::min(nearest[static_cast<std::size_t>(i)], distance);
      }
      if (cluster + 1 == k_)
        break;
      // Scale weights to avoid overflowing their sum before sampling.
      double maximum = *std::max_element(nearest.begin(), nearest.end());
      if (maximum == 0) {
        selected = 0;
        while (chosen[static_cast<std::size_t>(selected)])
          ++selected;
      } else {
        std::vector<double> weights = nearest;
        for (auto &value : weights)
          value /= maximum;
        std::discrete_distribution<Eigen::Index> sample(weights.begin(),
                                                        weights.end());
        selected = sample(rng.engine());
      }
    }
    return centers;
  }
  Eigen::Index k_, max_iterations_;
  double tolerance_;
  std::uint32_t seed_;
  int n_init_;
  std::optional<State> state_;
};
extern template class KMeans<float>;
extern template class KMeans<double>;
} // namespace kittenlearn::classical
