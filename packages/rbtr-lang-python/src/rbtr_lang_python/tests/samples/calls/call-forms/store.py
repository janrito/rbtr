class Store:
    def load(self):
        return 1

    def reload(self):
        return self.load()

    @classmethod
    def create(cls):
        return cls()
