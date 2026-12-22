#include "bindings.hpp"

NB_MODULE(_core, m) {
  m.attr("__version__") = KITTENLEARN_VERSION;
  kittenlearn::bindings::bind_errors();
  kittenlearn::bindings::bind_tensor(m);
  kittenlearn::bindings::bind_supervised(m);
  kittenlearn::bindings::bind_unsupervised(m);
  kittenlearn::bindings::bind_data(m);
  kittenlearn::bindings::bind_metrics(m);
  kittenlearn::bindings::bind_nn(m);
}
