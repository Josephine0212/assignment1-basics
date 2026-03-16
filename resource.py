# resource.py
# Windows compatibility shim for tests that import `resource`.

RLIMIT_AS = 9


def getrlimit(limit):
    return (-1, -1)


def setrlimit(limit, limits):
    return None