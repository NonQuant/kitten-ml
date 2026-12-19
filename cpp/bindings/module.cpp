#include <nanobind/nanobind.h>

NB_MODULE(_core, m) { m.attr("__version__") = KITTENLEARN_VERSION; }
