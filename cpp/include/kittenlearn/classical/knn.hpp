#pragma once
#include <kittenlearn/core/types.hpp>
#include <optional>
namespace kittenlearn::classical {
template <class T = float> class KNNClassifier {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct State {
    MatRM<T> X;
    Labels y;
    int n_classes = 0;
  };
  explicit KNNClassifier(Eigen::Index n_neighbors = 5);
  KNNClassifier &fit(Input X, const Eigen::Ref<const Labels> &y, int n_classes);
  MatRM<T> predict_proba(Input X) const;
  Labels predict(Input X) const;
  bool is_fitted() const noexcept { return state_.has_value(); }
  Eigen::Index n_neighbors() const noexcept { return k_; }
  const State &state() const;
  void set_state(State s);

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
  explicit KNNRegressor(Eigen::Index n_neighbors = 5);
  KNNRegressor &fit(Input X, Input y);
  MatRM<T> predict(Input X) const;
  bool is_fitted() const noexcept { return state_.has_value(); }
  Eigen::Index n_neighbors() const noexcept { return k_; }
  const State &state() const;
  void set_state(State s);

private:
  Eigen::Index k_;
  std::optional<State> state_;
};
extern template class KNNClassifier<float>;
extern template class KNNClassifier<double>;
extern template class KNNRegressor<float>;
extern template class KNNRegressor<double>;
} // namespace kittenlearn::classical
