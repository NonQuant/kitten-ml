#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace kittenlearn::metrics {

inline double accuracy(const Eigen::VectorXi &truth,
                       const Eigen::VectorXi &prediction) {
  if (truth.size() == 0)
    throw std::invalid_argument("metric inputs must not be empty");
  if (truth.size() != prediction.size())
    throw std::invalid_argument("metric inputs must have the same size");
  return (truth.array() == prediction.array()).cast<double>().mean();
}

struct ConfusionMatrix {
  // counts(i, j): true class labels(i), predicted class labels(j).
  Eigen::MatrixXi counts;
  Eigen::VectorXi labels;
};

inline ConfusionMatrix confusion_matrix(const Eigen::VectorXi &truth,
                                        const Eigen::VectorXi &prediction) {
  if (truth.size() == 0 || truth.size() != prediction.size())
    throw std::invalid_argument(
        "metric inputs must be nonempty and equal-sized");
  std::set<int> classes;
  for (Eigen::Index i = 0; i < truth.size(); ++i) {
    classes.insert(truth(i));
    classes.insert(prediction(i));
  }
  ConfusionMatrix result;
  result.labels.resize(classes.size());
  result.counts = Eigen::MatrixXi::Zero(classes.size(), classes.size());
  std::map<int, Eigen::Index> indices;
  Eigen::Index index = 0;
  for (int label : classes) {
    result.labels(index) = label;
    indices[label] = index++;
  }
  for (Eigen::Index i = 0; i < truth.size(); ++i)
    ++result.counts(indices.at(truth(i)), indices.at(prediction(i)));
  return result;
}

struct ClassScores {
  Eigen::VectorXd precision, recall, f1;
  Eigen::VectorXi support;
};

// Scores per class index 0..n_classes-1. A class that is never predicted has
// precision 0 and a class that never occurs has recall 0, as in scikit-learn.
inline ClassScores class_scores(const Eigen::VectorXi &truth,
                                const Eigen::VectorXi &prediction,
                                int n_classes) {
  if (truth.size() == 0 || truth.size() != prediction.size())
    throw std::invalid_argument(
        "metric inputs must be nonempty and equal-sized");
  if (n_classes <= 0)
    throw std::invalid_argument("n_classes must be positive");
  Eigen::VectorXi true_positive = Eigen::VectorXi::Zero(n_classes),
                  predicted = Eigen::VectorXi::Zero(n_classes),
                  actual = Eigen::VectorXi::Zero(n_classes);
  for (Eigen::Index i = 0; i < truth.size(); ++i) {
    const int t = truth(i), p = prediction(i);
    if (t < 0 || t >= n_classes || p < 0 || p >= n_classes)
      throw std::invalid_argument("labels must be class indices in "
                                  "[0, n_classes)");
    ++actual(t);
    ++predicted(p);
    if (t == p)
      ++true_positive(t);
  }
  ClassScores scores{Eigen::VectorXd::Zero(n_classes),
                     Eigen::VectorXd::Zero(n_classes),
                     Eigen::VectorXd::Zero(n_classes), actual};
  for (int c = 0; c < n_classes; ++c) {
    const double tp = true_positive(c);
    if (predicted(c) > 0)
      scores.precision(c) = tp / predicted(c);
    if (actual(c) > 0)
      scores.recall(c) = tp / actual(c);
    if (predicted(c) + actual(c) > 0)
      scores.f1(c) = 2 * tp / (predicted(c) + actual(c));
  }
  return scores;
}

inline double macro_average(const Eigen::VectorXd &per_class) {
  if (per_class.size() == 0)
    throw std::invalid_argument("macro average needs at least one class");
  return per_class.mean();
}

// Area under the ROC curve as the Mann-Whitney statistic: the probability
// that a random positive scores above a random negative, counting ties as
// one half. This equals the trapezoidal area that scikit-learn computes.
inline double roc_auc(const Eigen::VectorXi &is_positive,
                      const Eigen::VectorXd &score) {
  if (is_positive.size() == 0 || is_positive.size() != score.size())
    throw std::invalid_argument(
        "metric inputs must be nonempty and equal-sized");
  if (!score.allFinite())
    throw std::invalid_argument("scores must be finite");
  const auto n = is_positive.size();
  std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), Eigen::Index{0});
  std::sort(order.begin(), order.end(),
            [&](auto a, auto b) { return score(a) < score(b); });
  double positive_rank_sum = 0, positives = 0;
  for (std::size_t start = 0; start < order.size();) {
    std::size_t end = start;
    while (end < order.size() && score(order[end]) == score(order[start]))
      ++end;
    const double average_rank = (start + 1 + end) / 2.0;
    for (std::size_t i = start; i < end; ++i)
      if (is_positive(order[i]) != 0) {
        positive_rank_sum += average_rank;
        ++positives;
      }
    start = end;
  }
  const double negatives = static_cast<double>(n) - positives;
  if (positives == 0 || negatives == 0)
    throw std::invalid_argument(
        "ROC AUC needs both positive and negative samples");
  return (positive_rank_sum - positives * (positives + 1) / 2) /
         (positives * negatives);
}

// Macro average of one-vs-rest AUCs; scores(i, c) is the score of class c.
inline double roc_auc_ovr(const Eigen::VectorXi &truth,
                          const Eigen::MatrixXd &scores) {
  if (truth.size() != scores.rows() || scores.cols() < 2)
    throw std::invalid_argument(
        "scores need one row per sample and one column per class");
  Eigen::VectorXd per_class(scores.cols());
  for (Eigen::Index c = 0; c < scores.cols(); ++c)
    per_class(c) = roc_auc((truth.array() == c).cast<int>(), scores.col(c));
  return per_class.mean();
}

} // namespace kittenlearn::metrics
