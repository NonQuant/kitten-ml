#include "bindings.hpp"
#include <stdexcept>
#include <typeinfo>

namespace nb = nanobind;

namespace kittenlearn::bindings {
void bind_errors() {
  // The exceptions module owns the class for the lifetime of the interpreter.
  const nb::object base =
      nb::module_::import_("kittenlearn.exceptions").attr("KittenLearnError");
  nb::register_exception_translator(
      [](const std::exception_ptr &pointer, void *type) {
        try {
          std::rethrow_exception(pointer);
        } catch (const std::logic_error &error) {
          // Subclasses such as invalid_argument keep their built-in mapping.
          if (typeid(error) != typeid(std::logic_error))
            throw;
          PyErr_SetString(static_cast<PyObject *>(type), error.what());
        }
      },
      base.ptr());
}
} // namespace kittenlearn::bindings
