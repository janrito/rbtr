#include "store.hpp"

Store via_static() { return Store::create(); }

int via_value(Store store) { return store.load(); }

int via_reference(const Store& store) { return store.load(); }

int via_pointer(Store* store) { return store->load(); }

int via_declared() {
  Store store;
  return store.load();
}

int via_auto() {
  auto store = Store();
  return store.load();
}

class Holder {
 public:
  Store store;

  int run() { return store.load(); }
};

int via_factory() { return Store::create().load(); }
