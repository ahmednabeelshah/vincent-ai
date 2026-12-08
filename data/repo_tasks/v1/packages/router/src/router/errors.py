class RoutingError(Exception):
    """Base class for routing failures."""


class NotFound(RoutingError):
    def __init__(self, path):
        super().__init__(f"no route for {path}")
        self.path = path
