#pragma once
#include <nanobind/nanobind.h>

namespace kittenlearn::bindings {
void bind_tensor(nanobind::module_ &m);
} // namespace kittenlearn::bindings
