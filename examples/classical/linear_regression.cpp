#include <iostream>
#include <kittenlearn/classical/linear_regression.hpp>
#include <kittenlearn/metrics/regression.hpp>

int main() {
  kittenlearn::MatRM<double> X(5, 1), y(5, 1);
  X << -2, -1, 0, 1, 2;
  y = (2 * X.array() + 3).matrix();
  kittenlearn::classical::LinearRegression<double> model(0.1, 500);
  const double mse =
      kittenlearn::metrics::mean_squared_error(y, model.fit(X, y).predict(X));
  std::cout << "linear regression MSE: " << mse << '\n';
  return mse < 1e-8 ? 0 : 1;
}
