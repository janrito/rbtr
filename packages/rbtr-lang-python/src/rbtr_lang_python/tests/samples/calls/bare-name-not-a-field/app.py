from other import Other
from store import Store

store = Other()


class Holder:
    store: Store

    def run(self):
        return store.load()
