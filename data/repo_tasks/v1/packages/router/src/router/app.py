from .errors import NotFound
from .pattern import compile_pattern


def normalize(path):
    if not path.startswith("/"):
        path = "/" + path
    return path


class Router:
    def __init__(self):
        self._routes = []

    def add(self, method, template, handler):
        regex, params = compile_pattern(template)
        self._routes.append((method.upper(), regex, params, handler))

    def route(self, method, template):
        def register(handler):
            self.add(method, template, handler)
            return handler
        return register

    def match(self, method, path):
        path = normalize(path)
        for verb, regex, params, handler in self._routes:
            found = regex.match(path)
            if found and verb == method.upper():
                kwargs = {name: convert(value) for (name, convert), value in zip(params, found.groups())}
                return handler, kwargs
        raise NotFound(path)

    def dispatch(self, method, path):
        handler, kwargs = self.match(method, path)
        return handler(**kwargs)
