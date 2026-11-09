#pragma once
#include <kittenlearn/core/types.hpp>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>

namespace kittenlearn {
template <class T = float> class Storage {
public:
  explicit Storage(std::size_t size = 0, Device device = Device::CPU)
      : size_(size), device_(device) {
    (void)dtype_of<T>();
    if (device != Device::CPU)
      throw std::invalid_argument("unsupported device");
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("storage is too large");
    if (size) {
      T *buffer = static_cast<T *>(
          ::operator new[](size * sizeof(T), std::align_val_t{64}));
      data_ = std::shared_ptr<T>(
          buffer, [](T *p) { ::operator delete[](p, std::align_val_t{64}); });
    }
  }
  T *data() noexcept { return data_.get(); }
  const T *data() const noexcept { return data_.get(); }
  std::size_t size() const noexcept { return size_; }
  Device device() const noexcept { return device_; }
  Dtype dtype() const noexcept { return dtype_of<T>(); }

private:
  std::shared_ptr<T> data_;
  std::size_t size_;
  Device device_;
};
extern template class Storage<float>;
extern template class Storage<double>;
} // namespace kittenlearn
