#pragma once
#include <algorithm>
#include <kittenlearn/detail/validation.hpp>
#include <numeric>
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
  };
  struct State {
    Eigen::Index n_features = 0, n_outputs = 0;
    std::vector<Node> nodes;
  };
  bool is_fitted() const noexcept { return state_.has_value(); }
  const State &state() const {
    if (!state_)
      throw std::logic_error("DecisionTree must be fitted");
    return *state_;
  }
  void set_state(State s) {
    if (s.n_features <= 0 || s.n_outputs <= 0 || s.nodes.empty())
      throw std::invalid_argument("invalid tree dimensions");
    std::vector<int> incoming(s.nodes.size(), 0);
    for (std::size_t i = 0; i < s.nodes.size(); ++i) {
      const auto &n = s.nodes[i];
      if (n.value.size() != static_cast<std::size_t>(s.n_outputs) ||
          !std::isfinite(n.threshold))
        throw std::invalid_argument("invalid tree node values");
      for (T value : n.value)
        if (!std::isfinite(value))
          throw std::invalid_argument("tree values must be finite");
      if (n.feature == -1) {
        if (n.left != -1 || n.right != -1)
          throw std::invalid_argument("leaf has children");
        continue;
      }
      if (n.feature < 0 || n.feature >= s.n_features)
        throw std::invalid_argument("invalid split feature");
      for (auto child : {n.left, n.right}) {
        if (child <= static_cast<Eigen::Index>(i) ||
            child >= static_cast<Eigen::Index>(s.nodes.size()))
          throw std::invalid_argument("invalid tree child index");
        ++incoming[static_cast<std::size_t>(child)];
      }
    }
    for (std::size_t i = 1; i < incoming.size(); ++i)
      if (incoming[i] != 1)
        throw std::invalid_argument(
            "tree must be connected without shared nodes");
    state_ = std::move(s);
  }

protected:
  TreeEngine(int max_depth, int min_samples_split)
      : max_depth_(max_depth), min_split_(min_samples_split) {
    if (max_depth < 0 || min_samples_split < 2)
      throw std::invalid_argument("invalid tree stopping parameters");
  }
  void fit_data(Input X, Input y) {
    detail::validate_supervised(X, y);
    State s{X.cols(), y.cols(), {}};
    std::vector<Eigen::Index> rows(static_cast<std::size_t>(X.rows()));
    std::iota(rows.begin(), rows.end(), Eigen::Index{0});
    build(s, X, y, rows, 0);
    set_state(std::move(s));
  }
  MatRM<T> predict_values(Input X) const {
    const auto &s = state();
    detail::validate_feature_count(X, s.n_features);
    MatRM<T> out(X.rows(), s.n_outputs);
    for (Eigen::Index row = 0; row < X.rows(); ++row) {
      Eigen::Index index = 0;
      while (s.nodes[static_cast<std::size_t>(index)].feature >= 0) {
        const auto &node = s.nodes[static_cast<std::size_t>(index)];
        index = X(row, node.feature) <= node.threshold ? node.left : node.right;
      }
      const auto &value = s.nodes[static_cast<std::size_t>(index)].value;
      for (Eigen::Index j = 0; j < s.n_outputs; ++j)
        out(row, j) = value[static_cast<std::size_t>(j)];
    }
    return out;
  }

private:
  // Welford's centered sums avoid cancellation for targets with large offsets.
  static std::vector<double>
  prefix_errors(Input y, const std::vector<Eigen::Index> &rows, bool reverse) {
    std::vector<double> errors(rows.size() + 1, 0),
        mean(static_cast<std::size_t>(y.cols()), 0), m2(mean.size(), 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      auto row = rows[reverse ? rows.size() - 1 - i : i];
      double total = 0;
      for (Eigen::Index j = 0; j < y.cols(); ++j) {
        auto k = static_cast<std::size_t>(j);
        double value = static_cast<double>(y(row, j)), delta = value - mean[k];
        mean[k] += delta / static_cast<double>(i + 1);
        m2[k] += delta * (value - mean[k]);
        total += std::max(0.0, m2[k]);
      }
      errors[i + 1] = total;
    }
    return errors;
  }
  Eigen::Index build(State &s, Input X, Input y,
                     const std::vector<Eigen::Index> &rows, int depth) const {
    const auto index = static_cast<Eigen::Index>(s.nodes.size());
    Node node;
    node.value.resize(static_cast<std::size_t>(y.cols()), T(0));
    for (Eigen::Index j = 0; j < y.cols(); ++j) {
      double value = 0;
      for (auto row : rows)
        value +=
            static_cast<double>(y(row, j)) / static_cast<double>(rows.size());
      node.value[static_cast<std::size_t>(j)] = static_cast<T>(value);
    }
    s.nodes.push_back(node);
    if (depth >= max_depth_ ||
        rows.size() < static_cast<std::size_t>(min_split_))
      return index;
    double best = prefix_errors(y, rows, false).back();
    Eigen::Index best_feature = -1;
    T threshold = 0;
    for (Eigen::Index feature = 0; feature < X.cols(); ++feature) {
      auto sorted = rows;
      std::stable_sort(sorted.begin(), sorted.end(), [&](auto a, auto b) {
        return X(a, feature) < X(b, feature);
      });
      auto left = prefix_errors(y, sorted, false),
           right = prefix_errors(y, sorted, true);
      for (std::size_t i = 1; i < sorted.size(); ++i) {
        T lower = X(sorted[i - 1], feature), upper = X(sorted[i], feature);
        if (lower == upper)
          continue;
        double error = left[i] + right[sorted.size() - i];
        if (error < best) {
          best = error;
          best_feature = feature;
          threshold = lower / T(2) + upper / T(2);
          if (threshold >= upper)
            threshold = lower;
        }
      }
    }
    if (best_feature < 0)
      return index;
    std::vector<Eigen::Index> left, right;
    for (auto row : rows)
      (X(row, best_feature) <= threshold ? left : right).push_back(row);
    auto l = build(s, X, y, left, depth + 1),
         r = build(s, X, y, right, depth + 1);
    auto &split = s.nodes[static_cast<std::size_t>(index)];
    split.feature = best_feature;
    split.threshold = threshold;
    split.left = l;
    split.right = r;
    return index;
  }
  int max_depth_, min_split_;
  std::optional<State> state_;
};
template <class T = float> class DecisionTreeClassifier : public TreeEngine<T> {
  using Base = TreeEngine<T>;

public:
  using Input = typename Base::Input;
  using State = typename Base::State;
  explicit DecisionTreeClassifier(int max_depth = 20, int min_samples_split = 2)
      : Base(max_depth, min_samples_split) {}
  DecisionTreeClassifier &fit(Input X, const Eigen::Ref<const Labels> &y,
                              int n_classes) {
    detail::validate_features(X);
    detail::validate_labels(X.rows(), y, n_classes);
    MatRM<T> targets = MatRM<T>::Zero(X.rows(), n_classes);
    for (Eigen::Index i = 0; i < X.rows(); ++i)
      targets(i, y(i)) = T(1);
    this->fit_data(X, targets);
    return *this;
  }
  MatRM<T> predict_proba(Input X) const { return this->predict_values(X); }
  Labels predict(Input X) const {
    auto p = predict_proba(X);
    Labels out(X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i) {
      Eigen::Index label;
      p.row(i).maxCoeff(&label);
      out(i) = static_cast<std::int32_t>(label);
    }
    return out;
  }
  void set_state(State s) {
    for (const auto &n : s.nodes) {
      double mass = 0;
      for (T v : n.value) {
        if (v < 0)
          throw std::invalid_argument("negative class probability");
        mass += v;
      }
      if (std::abs(mass - 1) > 1e-5)
        throw std::invalid_argument("class probabilities must sum to one");
    }
    Base::set_state(std::move(s));
  }
};
template <class T = float> class DecisionTreeRegressor : public TreeEngine<T> {
public:
  using Input = typename TreeEngine<T>::Input;
  explicit DecisionTreeRegressor(int max_depth = 20, int min_samples_split = 2)
      : TreeEngine<T>(max_depth, min_samples_split) {}
  DecisionTreeRegressor &fit(Input X, Input y) {
    this->fit_data(X, y);
    return *this;
  }
  MatRM<T> predict(Input X) const { return this->predict_values(X); }
};
extern template class TreeEngine<float>;
extern template class TreeEngine<double>;
extern template class DecisionTreeClassifier<float>;
extern template class DecisionTreeClassifier<double>;
extern template class DecisionTreeRegressor<float>;
extern template class DecisionTreeRegressor<double>;
} // namespace kittenlearn::classical
