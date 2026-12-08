from minicli import run
from minicli.errors import UsageError
from minicli.parser import parse_args


def attempt(argv):
    try:
        return run(argv)
    except UsageError as error:
        return "usage:" + str(error)


def test_inline_values_and_precision():
    return [attempt(["stats", "--precision=2", "1", "2", "4"]), attempt(["stats", "--precision", "0", "1", "2", "4"]),
            attempt(["stats", "3", "4"])]


def test_terminator():
    spec = {"sort": {"type": "str"}, "reverse": {"type": "flag"}}
    return [parse_args(["--sort", "name", "--", "--reverse", "-x"], spec),
            attempt(["table", "--sort=value", "b:2", "a:1"])]


def test_errors():
    return [attempt(["stats", "--precision=x", "1"]), attempt(["stats", "--bogus=1", "1"]),
            attempt(["table", "--reverse=yes", "a:1"])]
