from tabular import parse_line, read_rows
from tabular.quoting import split_quoted


def test_quoted_delimiters():
    return [parse_line('a,"b,c",d'), parse_line(' "x" , y ,"  padded  "'), parse_line('"say ""hi""",2')]


def test_rows():
    return read_rows('name,quote\nann,"hello, world"\nbob,"a ""b"""\n')


def test_unterminated():
    try:
        split_quoted('a,"oops', ",")
        return "accepted"
    except ValueError:
        return "ValueError"


def test_other_delimiters():
    return [split_quoted('1\t"2\t3"\t', "\t"), parse_line("plain , fields")]
