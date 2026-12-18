"""Render the self-contained offline companion using the prespecified exports."""
from pathlib import Path
import json
import hashlib
import sys
import ast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def render():
    text = (HERE/"console.html.in").read_text()
    for file in ("language","skills"):
        data = json.loads((ROOT/f"vincent/lab/weights/{file}.json").read_text())
        raw = json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)
        key = hashlib.sha256(raw.encode()).hexdigest()
        assert key in {
            "8ef45f60639cdd1c6a6f90e8f1682d15d62fa95e260ed74e63cd72668a13379a",
            "474b6a2dc34fe9e1f87f451dc29c4db0618d53dbcf7f7505f4a4a4f83ca1098d"}
        text = text.replace("@"+file+"@",raw.replace("<",r"\u003c"))
    module = ast.parse((ROOT/"vincent/lab/language.py").read_text())
    groups = next(ast.literal_eval(t.value) for t in module.body if isinstance(t,ast.Assign) and
                  t.targets[0].id=="PHRASES")
    return text.replace("@allowed@",json.dumps([s for group in groups for s in group]))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(render())
