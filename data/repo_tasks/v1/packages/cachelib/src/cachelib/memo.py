import functools

_MISSING = object()


def memoize(cache):
    """Cache a function's results in ``cache`` keyed by its positional arguments."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args):
            value = cache.get_item(args, _MISSING)
            if value is _MISSING:
                value = function(*args)
                cache.put(args, value)
            return value
        wrapper.cache = cache
        return wrapper
    return decorate
