class Store {
 public:
  int load() { return 1; }

  int reload() { return this->load(); }

  static Store create() { return Store(); }
};
