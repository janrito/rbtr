class App {
    Store viaStatic() {
        return Store.create();
    }

    int viaParam(Store store) {
        return store.load();
    }

    int viaDeclared() {
        Store store = Store.create();
        return store.load();
    }

    int viaVar() {
        var store = new Store();
        return store.load();
    }

    Store field = new Store();

    int viaField() {
        return field.load();
    }

    int viaFactory() {
        return Store.create().load();
    }
}
