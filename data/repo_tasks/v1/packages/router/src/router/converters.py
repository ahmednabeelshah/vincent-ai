"""Path parameter converters: name -> (regex, python conversion)."""

CONVERTERS = {
    "str": (r"[^/]+", str),
    "int": (r"\d+", int),
    "path": (r".+", str),
}


def get_converter(kind):
    try:
        return CONVERTERS[kind]
    except KeyError:
        raise ValueError(f"unknown converter: {kind}") from None
