"""Read defaults from a simple ``key = value`` configuration text."""


def load_config(text):
    settings = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"line {number}: expected key = value")
        settings[key.strip()] = value.strip()
    return settings
