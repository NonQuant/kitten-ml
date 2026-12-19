#include <kittenlearn/classical/linear_regression.hpp>
#include <kittenlearn/classical/logistic_regression.hpp>
namespace kittenlearn::classical {
template class LinearRegression<float>;
template class LinearRegression<double>;
template class LogisticRegression<float>;
template class LogisticRegression<double>;
} // namespace kittenlearn::classical
