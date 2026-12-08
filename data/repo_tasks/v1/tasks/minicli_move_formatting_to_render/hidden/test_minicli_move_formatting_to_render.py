import importlib


def test_modules():
    out = []
    for name in ("minicli.render", "minicli.formatting"):
        try:
            importlib.import_module(name)
            out.append(name + ":ok")
        except ImportError as error:
            out.append(name + ":" + type(error).__name__)
    return out


def test_behaviour_preserved():
    import minicli
    from minicli.render import fmt_number, render_kv
    return [minicli.run(["table", "x:1", "yy:22"]), minicli.render_table([{"name": "a"}], ["name", "value"]),
            render_kv({"b": 1, "a": 2}), fmt_number(2.6), minicli.run(["stats", "1", "2"])]
