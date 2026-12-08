"""Wrap handlers with cross-cutting behaviour (logging, header defaults)."""


def with_defaults(handler, **defaults):
    def wrapped(**kwargs):
        merged = dict(defaults)
        merged.update(kwargs)
        return handler(**merged)
    wrapped.__name__ = getattr(handler, "__name__", "handler")
    return wrapped


def chain(handler, *layers):
    for layer in reversed(layers):
        handler = layer(handler)
    return handler
