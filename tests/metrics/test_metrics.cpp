#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <kittenlearn/metrics.hpp>
#include <limits>

TEST_CASE("Classification metrics retain arbitrary and predicted-only labels",
          "[metrics]") {
  Eigen::VectorXi truth(4), prediction(4);
  truth << -5, -5, 9, 9;
  prediction << -5, 9, 9, 20;
  REQUIRE(kittenlearn::metrics::accuracy(truth, prediction) == 0.5);
  const auto confusion =
      kittenlearn::metrics::confusion_matrix(truth, prediction);
  Eigen::Vector3i labels;
  labels << -5, 9, 20;
  Eigen::Matrix3i counts;
  counts << 1, 1, 0, 0, 1, 1, 0, 0, 0;
  REQUIRE(confusion.labels == labels);
  REQUIRE(confusion.counts == counts);
  REQUIRE_THROWS_AS(
      kittenlearn::metrics::accuracy(Eigen::VectorXi(), prediction),
      std::invalid_argument);
  REQUIRE_THROWS_AS(
      kittenlearn::metrics::confusion_matrix(truth, Eigen::VectorXi()),
      std::invalid_argument);
}

TEST_CASE("Regression metrics match hand-computed and multi-output scores",
          "[metrics]") {
  Eigen::MatrixXd truth(3, 1), prediction(3, 1);
  truth << 1, 2, 3;
  prediction << 1, 2, 2;
  REQUIRE(std::abs(kittenlearn::metrics::mean_squared_error(truth, prediction) -
                   1.0 / 3) < 1e-12);
  REQUIRE(kittenlearn::metrics::r2_score(truth, prediction) == 0.5);
  REQUIRE(kittenlearn::metrics::r2_score(truth, truth) == 1);
  Eigen::MatrixXd multi_truth(3, 2), multi_prediction(3, 2);
  multi_truth.col(0) = truth;
  multi_truth.col(1).setConstant(7);
  multi_prediction.col(0) = prediction;
  multi_prediction.col(1).setConstant(6);
  REQUIRE(kittenlearn::metrics::r2_score(multi_truth, multi_prediction) ==
          0.25);
  REQUIRE(kittenlearn::metrics::r2_score(multi_truth, multi_truth) == 1);
  prediction.setConstant(20);
  REQUIRE(kittenlearn::metrics::r2_score(truth, prediction) < 0);
  REQUIRE_THROWS_AS(kittenlearn::metrics::r2_score(Eigen::MatrixXd::Ones(1, 1),
                                                   Eigen::MatrixXd::Ones(1, 1)),
                    std::invalid_argument);
  prediction(0, 0) = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(kittenlearn::metrics::r2_score(truth, prediction),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(kittenlearn::metrics::mean_squared_error(truth, prediction),
                    std::invalid_argument);
}

TEST_CASE("Per-class precision, recall and F1 match hand-computed counts",
          "[metrics]") {
  Eigen::VectorXi truth(6), prediction(6);
  truth << 0, 0, 1, 1, 2, 2;
  prediction << 0, 1, 1, 1, 0, 0;
  const auto scores = kittenlearn::metrics::class_scores(truth, prediction, 4);
  Eigen::Vector4d precision(1.0 / 3, 2.0 / 3, 0, 0), recall(0.5, 1, 0, 0),
      f1(0.4, 0.8, 0, 0);
  Eigen::Vector4i support(2, 2, 2, 0);
  REQUIRE(scores.precision.isApprox(precision));
  REQUIRE(scores.recall.isApprox(recall));
  REQUIRE(scores.f1.isApprox(f1));
  REQUIRE(scores.support == support);
  REQUIRE(kittenlearn::metrics::macro_average(scores.recall) == 0.375);
  prediction(0) = 4;
  REQUIRE_THROWS_AS(kittenlearn::metrics::class_scores(truth, prediction, 4),
                    std::invalid_argument);
}

TEST_CASE("ROC AUC counts ties as one half", "[metrics]") {
  Eigen::VectorXi positive(4);
  positive << 0, 0, 1, 1;
  Eigen::VectorXd score(4);
  score << 0.1, 0.4, 0.35, 0.8;
  REQUIRE(kittenlearn::metrics::roc_auc(positive, score) == 0.75);
  score << 0.5, 0.5, 0.5, 0.5;
  REQUIRE(kittenlearn::metrics::roc_auc(positive, score) == 0.5);
  score << 0.1, 0.5, 0.5, 0.9;
  REQUIRE(kittenlearn::metrics::roc_auc(positive, score) == 0.875);
  REQUIRE_THROWS_AS(
      kittenlearn::metrics::roc_auc(Eigen::VectorXi::Zero(4), score),
      std::invalid_argument);
}

TEST_CASE("One-vs-rest ROC AUC averages the per-class areas", "[metrics]") {
  Eigen::VectorXi truth(4);
  truth << 0, 1, 2, 2;
  Eigen::MatrixXd scores(4, 3);
  scores << 0.8, 0.1, 0.1, 0.3, 0.6, 0.1, 0.2, 0.2, 0.6, 0.5, 0.3, 0.2;
  // Class 0: 1, class 1: 1, class 2: positives 0.6, 0.2 vs 0.1, 0.1 -> 1.
  REQUIRE(kittenlearn::metrics::roc_auc_ovr(truth, scores) == 1);
  scores(3, 2) = 0.05;
  // Class 2 now ranks one positive below both negatives: 2 of 4 pairs.
  REQUIRE(kittenlearn::metrics::roc_auc_ovr(truth, scores) ==
          Catch::Approx((1 + 1 + 0.5) / 3.0));
}

TEST_CASE("MAE and RMSE average over outputs like scikit-learn", "[metrics]") {
  Eigen::MatrixXd truth(2, 2), prediction(2, 2);
  truth << 0, 0, 0, 0;
  prediction << 3, 1, 4, 1;
  REQUIRE(kittenlearn::metrics::mean_absolute_error(truth, prediction) == 2.25);
  REQUIRE(kittenlearn::metrics::root_mean_squared_error(truth, prediction) ==
          Catch::Approx((std::sqrt(12.5) + 1) / 2));
  REQUIRE_THROWS_AS(kittenlearn::metrics::mean_absolute_error(
                        truth, Eigen::MatrixXd::Zero(3, 2)),
                    std::invalid_argument);
}
