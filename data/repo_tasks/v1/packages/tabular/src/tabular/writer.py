def format_row(values, delimiter=","):
    """Render values as one delimited line (no quoting)."""
    return delimiter.join("" if value is None else str(value) for value in values)


def write_rows(rows, columns, delimiter=","):
    lines = [delimiter.join(columns)]
    lines += [format_row([row.get(column) for column in columns], delimiter) for row in rows]
    return "\n".join(lines) + "\n"
