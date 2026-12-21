#include <algorithm>
#include <cmath>
#include <kittenlearn/classical/decision_tree.hpp>
#include <kittenlearn/detail/validation.hpp>
#include <numeric>
namespace kittenlearn::classical {
namespace {
// Welford's centered sums avoid cancellation for targets with large offsets.
template <class T>
std::vector<double> prefix_errors(const Eigen::Ref<const MatRM<T>> &y,
                                  const std::vector<Eigen::Index> &rows,
                                  bool reverse) {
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
} // namespace

template <class T>
const typename TreeEngine<T>::State &TreeEngine<T>::state() const {
  if (!state_)
    throw std::logic_error("DecisionTree must be fitted");
  return *state_;
}
template <class T> void TreeEngine<T>::set_state(State s) {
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
template <class T>
TreeEngine<T>::TreeEngine(int max_depth, int min_samples_split,
                          int min_samples_leaf)
    : max_depth_(max_depth), min_split_(min_samples_split),
      min_leaf_(min_samples_leaf) {
  if (max_depth < 0 || min_samples_split < 2 || min_samples_leaf < 1)
    throw std::invalid_argument("invalid tree stopping parameters");
}
template <class T> void TreeEngine<T>::fit_data(Input X, Input y) {
  detail::validate_features_with_nan(X);
  detail::validate_features(y, "y");
  if (X.rows() != y.rows())
    throw std::invalid_argument("X and y must have the same number of samples");
  State s{X.cols(), y.cols(), {}};
  std::vector<Eigen::Index> rows(static_cast<std::size_t>(X.rows()));
  std::iota(rows.begin(), rows.end(), Eigen::Index{0});
  build(s, X, y, rows, 0);
  set_state(std::move(s));
}
template <class T> MatRM<T> TreeEngine<T>::predict_values(Input X) const {
  const auto &s = state();
  detail::validate_feature_count(X, s.n_features, true);
  MatRM<T> out(X.rows(), s.n_outputs);
  for (Eigen::Index row = 0; row < X.rows(); ++row) {
    Eigen::Index index = 0;
    while (s.nodes[static_cast<std::size_t>(index)].feature >= 0) {
      const auto &node = s.nodes[static_cast<std::size_t>(index)];
      const T value = X(row, node.feature);
      const bool goes_left =
          std::isnan(value) ? node.missing_left : value <= node.threshold;
      index = goes_left ? node.left : node.right;
    }
    const auto &value = s.nodes[static_cast<std::size_t>(index)].value;
    for (Eigen::Index j = 0; j < s.n_outputs; ++j)
      out(row, j) = value[static_cast<std::size_t>(j)];
  }
  return out;
}
template <class T>
typename TreeEngine<T>::Candidate
TreeEngine<T>::best_split(Input X, Input y,
                          const std::vector<Eigen::Index> &rows) const {
  Candidate best;
  const double all_rows_error = prefix_errors<T>(y, rows, false).back();
  for (Eigen::Index feature = 0; feature < X.cols(); ++feature) {
    std::vector<Eigen::Index> sorted;
    for (auto row : rows)
      if (!std::isnan(X(row, feature)))
        sorted.push_back(row);
    if (sorted.size() < 2)
      continue;
    std::stable_sort(sorted.begin(), sorted.end(), [&](auto a, auto b) {
      return X(a, feature) < X(b, feature);
    });
    // Rows missing this feature are left out of the score, so the gain is
    // measured against the error of the rows that have it.
    auto left = prefix_errors<T>(y, sorted, false),
         right = prefix_errors<T>(y, sorted, true);
    const double parent =
        sorted.size() == rows.size() ? all_rows_error : left.back();
    const auto leaf = static_cast<std::size_t>(min_leaf_);
    for (std::size_t i = leaf; i + leaf <= sorted.size(); ++i) {
      T lower = X(sorted[i - 1], feature), upper = X(sorted[i], feature);
      if (lower == upper)
        continue;
      double gain = parent - (left[i] + right[sorted.size() - i]);
      if (gain > best.gain) {
        best.gain = gain;
        best.feature = feature;
        best.threshold = lower / T(2) + upper / T(2);
        if (best.threshold >= upper)
          best.threshold = lower;
        best.missing_left = 2 * i >= sorted.size();
      }
    }
  }
  return best;
}
template <class T>
Eigen::Index TreeEngine<T>::build(State &s, Input X, Input y,
                                  const std::vector<Eigen::Index> &rows,
                                  int depth) const {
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
  if (depth >= max_depth_ || rows.size() < static_cast<std::size_t>(min_split_))
    return index;
  const auto split = best_split(X, y, rows);
  if (split.feature < 0)
    return index;
  std::vector<Eigen::Index> left, right;
  for (auto row : rows) {
    const T value = X(row, split.feature);
    const bool goes_left =
        std::isnan(value) ? split.missing_left : value <= split.threshold;
    (goes_left ? left : right).push_back(row);
  }
  auto l = build(s, X, y, left, depth + 1),
       r = build(s, X, y, right, depth + 1);
  auto &parent = s.nodes[static_cast<std::size_t>(index)];
  parent.feature = split.feature;
  parent.threshold = split.threshold;
  parent.missing_left = split.missing_left;
  parent.left = l;
  parent.right = r;
  return index;
}

template <class T>
DecisionTreeClassifier<T> &
DecisionTreeClassifier<T>::fit(Input X, const Eigen::Ref<const Labels> &y,
                               int n_classes) {
  detail::validate_features_with_nan(X);
  detail::validate_labels(X.rows(), y, n_classes);
  MatRM<T> targets = MatRM<T>::Zero(X.rows(), n_classes);
  for (Eigen::Index i = 0; i < X.rows(); ++i)
    targets(i, y(i)) = T(1);
  this->fit_data(X, targets);
  return *this;
}
template <class T> Labels DecisionTreeClassifier<T>::predict(Input X) const {
  auto p = predict_proba(X);
  Labels out(X.rows());
  for (Eigen::Index i = 0; i < X.rows(); ++i) {
    Eigen::Index label;
    p.row(i).maxCoeff(&label);
    out(i) = static_cast<std::int32_t>(label);
  }
  return out;
}
template <class T> void DecisionTreeClassifier<T>::set_state(State s) {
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

template <class T>
DecisionTreeRegressor<T> &DecisionTreeRegressor<T>::fit(Input X, Input y) {
  this->fit_data(X, y);
  return *this;
}

template class TreeEngine<float>;
template class TreeEngine<double>;
template class DecisionTreeClassifier<float>;
template class DecisionTreeClassifier<double>;
template class DecisionTreeRegressor<float>;
template class DecisionTreeRegressor<double>;
} // namespace kittenlearn::classical
