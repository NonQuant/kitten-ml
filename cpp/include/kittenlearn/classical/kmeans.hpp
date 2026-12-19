#pragma once
#include <kittenlearn/core/random.hpp>
#include <kittenlearn/core/types.hpp>
#include <optional>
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
                  int n_init = 10);
  KMeans &fit(Input X);
  Labels predict(Input X) const;
  Labels fit_predict(Input X);
  const MatRM<T> &centroids() const { return state().centroids; }
  const Labels &labels() const { return state().labels; }
  double inertia() const { return state().inertia; }
  Eigen::Index n_iterations() const noexcept {
    return state_ ? state_->n_iterations : 0;
  }
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const;
  void set_state(State s);

private:
  static Labels assign(Input X, const MatRM<T> &centers);
  MatRM<T> initialize(Input X, Random &rng) const;
  Eigen::Index k_, max_iterations_;
  double tolerance_;
  std::uint32_t seed_;
  int n_init_;
  std::optional<State> state_;
};
extern template class KMeans<float>;
extern template class KMeans<double>;
} // namespace kittenlearn::classical
