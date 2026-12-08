from .errors import UsageError


def parse_args(argv, spec):
    """Parse ``argv`` against ``spec`` ({name: {"type": "int"|"str"|"flag", "default": ...}}).

    Returns (options, positionals).
    """
    options = {name: rule.get("default", False if rule["type"] == "flag" else None)
               for name, rule in spec.items()}
    positionals = []
    items = list(argv)
    while items:
        item = items.pop(0)
        if item.startswith("--"):
            name = item[2:]
            if name not in spec:
                raise UsageError(f"unknown option --{name}")
            rule = spec[name]
            if rule["type"] == "flag":
                options[name] = True
                continue
            if not items:
                raise UsageError(f"--{name} needs a value")
            options[name] = _convert(name, rule["type"], items.pop(0))
        else:
            positionals.append(item)
    return options, positionals


def _convert(name, kind, raw):
    if kind == "int":
        try:
            return int(raw)
        except ValueError:
            raise UsageError(f"--{name} expects an integer") from None
    return raw
