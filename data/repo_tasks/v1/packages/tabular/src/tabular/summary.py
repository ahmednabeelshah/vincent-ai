from .reader import read_rows
from .types import infer


def column(rows, name):
    return [infer(row[name]) for row in rows]


def column_stats(text, name, delimiter=","):
    """Count, min, max and mean of a numeric column."""
    values = column(read_rows(text, delimiter), name)
    lowest = min(values)
    highest = max(values)
    return {"count": len(values), "min": lowest, "max": highest,
            "mean": round(sum(values) / len(values), 4)}
