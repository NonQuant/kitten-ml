#include <kittenlearn/classical/kmeans.hpp>
#include <kittenlearn/classical/pca.hpp>
namespace kittenlearn::classical {
template class KMeans<float>;
template class KMeans<double>;
template class PCA<float>;
template class PCA<double>;
} // namespace kittenlearn::classical
