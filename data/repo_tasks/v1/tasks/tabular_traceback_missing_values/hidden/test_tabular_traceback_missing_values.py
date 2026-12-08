from tabular import column_stats
from tabular.types import infer

CSV = "region,amount\nnorth,10\nsouth,n/a\neast,\nwest,2.5\nnorth,-\ncentral,NA\nsouth,7\n"


def test_mixed_missing():
    return column_stats(CSV, "amount")


def test_all_missing():
    return column_stats("a,b\n1,N/A\n2,-\n", "b")


def test_infer():
    return [infer(x) for x in ["12", " 3.5 ", "n/a", "Na", "-", "", "abc", "-4"]]


def test_clean_column():
    return column_stats("x\n1\n2\n4\n", "x")
