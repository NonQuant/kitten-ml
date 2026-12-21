#pragma once
#include <kittenlearn/core/types.hpp>
#include <optional>
namespace kittenlearn::classical {
template <class T = float> class PCA {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<double> mean, covariance, explained_variance,
        explained_variance_ratio;
    MatRM<T> components;
  };
  explicit PCA(Eigen::Index n_components);
  PCA &fit(Input X);
  MatRM<T> transform(Input X) const;
  MatRM<T> inverse_transform(Input Z) const;
  MatRM<T> fit_transform(Input X);
  const MatRM<T> &components() const { return state().components; }
  const MatRM<double> &explained_variance() const {
    return state().explained_variance;
  }
  const MatRM<double> &explained_variance_ratio() const {
    return state().explained_variance_ratio;
  }
  const MatRM<double> &covariance() const { return state().covariance; }
  const MatRM<double> &mean() const { return state().mean; }
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const;
  void set_state(State s);

private:
  Eigen::Index n_components_;
  std::optional<State> state_;
};
extern template class PCA<float>;
extern template class PCA<double>;
} // namespace kittenlearn::classical
