#pragma once
#include <kittenlearn/core/types.hpp>
#include <optional>
#include <vector>
namespace kittenlearn::classical {
template <class T> class TreeEngine {
public:
  using Input = Eigen::Ref<const MatRM<T>>;
  struct Node {
    Eigen::Index feature = -1, left = -1, right = -1;
    T threshold = 0;
    std::vector<T> value;
    // Rows missing the split feature follow the child that received more
    // training rows.
    bool missing_left = true;
  };
  struct State {
    Eigen::Index n_features = 0, n_outputs = 0;
    std::vector<Node> nodes;
  };
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const;
  void set_state(State s);

protected:
  TreeEngine(int max_depth, int min_samples_split, int min_samples_leaf);
  void fit_data(Input X, Input y);
  MatRM<T> predict_values(Input X) const;

private:
  struct Candidate {
    Eigen::Index feature = -1;
    T threshold = 0;
    double gain = 0;
    bool missing_left = true;
  };
  Candidate best_split(Input X, Input y,
                       const std::vector<Eigen::Index> &rows) const;
  Eigen::Index build(State &s, Input X, Input y,
                     const std::vector<Eigen::Index> &rows, int depth) const;
  int max_depth_, min_split_, min_leaf_;
  std::optional<State> state_;
};
template <class T = float> class DecisionTreeClassifier : public TreeEngine<T> {
  using Base = TreeEngine<T>;

public:
  using Input = typename Base::Input;
  using State = typename Base::State;
  explicit DecisionTreeClassifier(int max_depth = 20, int min_samples_split = 2,
                                  int min_samples_leaf = 1)
      : Base(max_depth, min_samples_split, min_samples_leaf) {}
  DecisionTreeClassifier &fit(Input X, const Eigen::Ref<const Labels> &y,
                              int n_classes);
  MatRM<T> predict_proba(Input X) const { return this->predict_values(X); }
  Labels predict(Input X) const;
  void set_state(State s);
};
template <class T = float> class DecisionTreeRegressor : public TreeEngine<T> {
public:
  using Input = typename TreeEngine<T>::Input;
  explicit DecisionTreeRegressor(int max_depth = 20, int min_samples_split = 2,
                                 int min_samples_leaf = 1)
      : TreeEngine<T>(max_depth, min_samples_split, min_samples_leaf) {}
  DecisionTreeRegressor &fit(Input X, Input y);
  MatRM<T> predict(Input X) const { return this->predict_values(X); }
};
extern template class TreeEngine<float>;
extern template class TreeEngine<double>;
extern template class DecisionTreeClassifier<float>;
extern template class DecisionTreeClassifier<double>;
extern template class DecisionTreeRegressor<float>;
extern template class DecisionTreeRegressor<double>;
} // namespace kittenlearn::classical
