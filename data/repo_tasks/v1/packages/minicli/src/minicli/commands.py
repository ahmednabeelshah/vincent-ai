from .errors import UsageError
from .formatting import fmt_number, render_kv, render_table
from .parser import parse_args

STATS = {"precision": {"type": "int", "default": 1}}
TABLE = {"sort": {"type": "str", "default": None}, "reverse": {"type": "flag"}}


def cmd_stats(argv):
    options, values = parse_args(argv, STATS)
    numbers = [float(value) for value in values]
    if not numbers:
        raise UsageError("stats needs at least one number")
    mean = sum(numbers) / len(numbers)
    return render_kv({"count": len(numbers), "mean": fmt_number(mean, options["precision"]),
                      "max": fmt_number(max(numbers), options["precision"])})


def cmd_table(argv):
    options, cells = parse_args(argv, TABLE)
    rows = [dict(zip(("name", "value"), cell.split(":", 1))) for cell in cells]
    if options["sort"]:
        rows.sort(key=lambda row: row.get(options["sort"], ""), reverse=options["reverse"])
    return render_table(rows, ["name", "value"])


COMMANDS = {"stats": cmd_stats, "table": cmd_table}


def run(argv):
    if not argv or argv[0] not in COMMANDS:
        raise UsageError("usage: minicli {" + ",".join(sorted(COMMANDS)) + "} ...")
    return COMMANDS[argv[0]](argv[1:])
