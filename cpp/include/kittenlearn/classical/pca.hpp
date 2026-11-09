#pragma once
#include <Eigen/Eigenvalues>
#include <kittenlearn/detail/validation.hpp>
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
  explicit PCA(Eigen::Index n_components) : n_components_(n_components) {
    if (n_components <= 0)
      throw std::invalid_argument("n_components must be positive");
  }
  PCA &fit(Input X) {
    detail::validate_features(X);
    if (X.rows() < 2 || n_components_ > X.cols())
      throw std::invalid_argument(
          "PCA needs at least two samples and n_components <= n_features");
    State s;
    MatRM<double> wide = X.template cast<double>();
    s.mean = wide.colwise().mean();
    MatRM<double> centered = wide.rowwise() - s.mean.row(0);
    s.covariance =
        (centered.transpose() * centered) / static_cast<double>(X.rows() - 1);
    if (!s.covariance.allFinite())
      throw std::overflow_error("PCA covariance overflow");
    Eigen::SelfAdjointEigenSolver<MatRM<double>> solver(s.covariance);
    if (solver.info() != Eigen::Success)
      throw std::runtime_error("PCA eigendecomposition failed");
    s.components.resize(n_components_, X.cols());
    s.explained_variance.resize(n_components_, 1);
    s.explained_variance_ratio.resize(n_components_, 1);
    const double total = std::max(0.0, s.covariance.trace());
    for (Eigen::Index i = 0; i < n_components_; ++i) {
      const auto source = X.cols() - 1 - i;
      s.components.row(i) =
          solver.eigenvectors().col(source).transpose().template cast<T>();
      s.explained_variance(i, 0) = std::max(0.0, solver.eigenvalues()(source));
      s.explained_variance_ratio(i, 0) =
          total > 0 ? s.explained_variance(i, 0) / total : 0;
    }
    set_state(std::move(s));
    return *this;
  }
  MatRM<T> transform(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.components.cols());
    MatRM<double> wide = X.template cast<double>();
    return ((wide.rowwise() - s.mean.row(0)) *
            s.components.template cast<double>().transpose())
        .template cast<T>();
  }
  MatRM<T> fit_transform(Input X) {
    fit(X);
    return transform(X);
  }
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
  const State &state() const {
    if (!state_)
      throw std::logic_error("PCA must be fitted");
    return *state_;
  }
  void set_state(State s) {
    detail::validate_features(s.components);
    detail::validate_features(s.mean);
    detail::validate_features(s.covariance);
    detail::validate_features(s.explained_variance);
    detail::validate_features(s.explained_variance_ratio);
    auto features = s.components.cols();
    if (s.components.rows() != n_components_ || n_components_ > features ||
        s.mean.rows() != 1 || s.mean.cols() != features ||
        s.covariance.rows() != features || s.covariance.cols() != features ||
        s.explained_variance.rows() != n_components_ ||
        s.explained_variance.cols() != 1 ||
        s.explained_variance_ratio.rows() != n_components_ ||
        s.explained_variance_ratio.cols() != 1 ||
        (s.explained_variance.array() < 0).any() ||
        (s.explained_variance_ratio.array() < 0).any() ||
        (s.explained_variance_ratio.array() > 1 + 1e-10).any() ||
        !s.covariance.isApprox(s.covariance.transpose(), 1e-10))
      throw std::invalid_argument("invalid PCA state");
    state_ = std::move(s);
  }

private:
  Eigen::Index n_components_;
  std::optional<State> state_;
};
extern template class PCA<float>;
extern template class PCA<double>;
} // namespace kittenlearn::classical
