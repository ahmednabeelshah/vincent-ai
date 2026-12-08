def parse_line(line, delimiter=","):
    """Split one record into stripped fields."""
    return [field.strip() for field in line.split(delimiter)]


def read_rows(text, delimiter=","):
    """Parse ``text`` with a header line into a list of dicts; blank lines are skipped."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    header = parse_line(lines[0], delimiter)
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        fields = parse_line(line, delimiter)
        if len(fields) != len(header):
            raise ValueError(f"line {number}: expected {len(header)} fields, got {len(fields)}")
        rows.append(dict(zip(header, fields)))
    return rows
