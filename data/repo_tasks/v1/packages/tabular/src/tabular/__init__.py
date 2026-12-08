"""Minimal delimited-text parsing and column statistics."""
from .reader import parse_line, read_rows
from .summary import column_stats

__all__ = ["parse_line", "read_rows", "column_stats"]
