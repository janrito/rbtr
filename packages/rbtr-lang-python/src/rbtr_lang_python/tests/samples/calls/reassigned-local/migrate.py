from ops import AddField, RemoveField


def migrate():
    operation = AddField()
    operation = RemoveField()
    return operation.run()


def before_and_after():
    operation = AddField()
    first = operation.run()
    operation = RemoveField()
    return first, operation.run()
