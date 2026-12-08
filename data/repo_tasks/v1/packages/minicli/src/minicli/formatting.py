def fmt_number(value, precision=None):
    """Format a number for display."""
    return str(round(value))


def render_kv(mapping):
    return "\n".join(f"{key}={mapping[key]}" for key in sorted(mapping))


def render_table(rows, columns):
    widths = [max([len(column)] + [len(str(row.get(column, ""))) for row in rows]) for column in columns]
    lines = ["  ".join(column.ljust(width) for column, width in zip(columns, widths)).rstrip()]
    for row in rows:
        lines.append("  ".join(str(row.get(column, "")).ljust(width)
                               for column, width in zip(columns, widths)).rstrip())
    return "\n".join(lines)
