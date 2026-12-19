#include <kittenlearn/classical/decision_tree.hpp>
#include <kittenlearn/classical/linear_regression.hpp>
#include <kittenlearn/classical/logistic_regression.hpp>
namespace kittenlearn::classical {
template class LinearRegression<float>;
template class LinearRegression<double>;
template class LogisticRegression<float>;
template class LogisticRegression<double>;
template class TreeEngine<float>;
template class TreeEngine<double>;
template class DecisionTreeClassifier<float>;
template class DecisionTreeClassifier<double>;
template class DecisionTreeRegressor<float>;
template class DecisionTreeRegressor<double>;
} // namespace kittenlearn::classical
