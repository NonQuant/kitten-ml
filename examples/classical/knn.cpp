#include <kittenlearn/classical/knn.hpp>
#include <kittenlearn/metrics/classification.hpp>

#include <Eigen/Dense>
#include <iostream>

int main() {
  kittenlearn::MatRM<double> X_train(6, 2);
  X_train << 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 5.0, 5.0, 5.0, 6.0, 6.0, 5.0;
  Eigen::VectorXi y_train(6);
  y_train << 0, 0, 0, 1, 1, 1;

  kittenlearn::MatRM<double> X_test(2, 2);
  X_test << 0.5, 0.5, 5.5, 5.5;
  Eigen::VectorXi expected(2);
  expected << 0, 1;

  kittenlearn::classical::KNNClassifier<double> model(3);
  const Eigen::VectorXi predicted =
      model.fit(X_train, y_train, 2).predict(X_test);
  std::cout << "predictions: " << predicted.transpose() << '\n';
  std::cout << "accuracy: "
            << kittenlearn::metrics::accuracy(expected, predicted) << '\n';
}
