from store import Store


def via_class():
    return Store.create()


def via_param(store: Store):
    return store.load()


def via_constructor():
    store = Store()
    return store.load()


def via_annotated():
    store: Store = Store.create()
    return store.load()


class Holder:
    store: Store

    def run(self):
        return self.store.load()


def via_factory():
    return Store.create().load()
