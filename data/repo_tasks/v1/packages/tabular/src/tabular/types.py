def infer(value):
    """Convert a field to int or float when it looks numeric, else keep the string."""
    text = value.strip()
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text
