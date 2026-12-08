import re

from .converters import get_converter

_PARAM = re.compile(r"<(?:(\w+):)?(\w+)>")


def compile_pattern(template):
    """Compile a route template such as ``/users/<int:uid>`` to (regex, [(name, convert)])."""
    if not template.startswith("/"):
        raise ValueError("route templates must start with '/'")
    parts, params, pos = [], [], 0
    for match in _PARAM.finditer(template):
        parts.append(template[pos:match.start()])
        regex, convert = get_converter(match.group(1) or "str")
        parts.append(f"({regex})")
        params.append((match.group(2), convert))
        pos = match.end()
    parts.append(template[pos:])
    return re.compile("^" + "".join(parts) + "$"), params
