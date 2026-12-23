"""Writes notebooks/research/cpu_native_folded_cumulative_v1.py: the cumulative chain notebook with the folded child (folded_cumulative.child_main),
its own status name, and the source digest of this checkout. Usage from the repository root: python3 experiments/cpu_folding/make_folded_segment_notebook.py ARM SEED EXPECT_STEP SEGMENT
[noise]. With "noise" it writes notebooks/research/cpu_native_folded_noise_v1.py instead: the gradient noise null (folded_cumulative.child_main_noise,
docs/research_intelligence/FOLDED_NOISE_FLOOR_PREREG_20261223.md)."""
import hashlib
import json
import re
import sys
from pathlib import Path

SRC = "notebooks/research/cpu_native_cumulative_v1.py"
OUT = "notebooks/research/cpu_native_folded_cumulative_v1.py"


def main(arm: str, seed: int, expect: int, segment: int, noise: bool = False) -> None:
    out_path = "notebooks/research/cpu_native_folded_noise_v1.py" if noise else OUT
    s = Path(SRC).read_text()

    def sub(a, b):
        nonlocal s
        if s.count(a) != 1:
            raise SystemExit(f"template changed: {a[:60]}")
        s = s.replace(a, b)

    if noise:
        sub("# Cumulative native learning, one segment (free CPU):",
            "# Folded noise floor null (isolated chain directory, per step gradient noise of the measured folding error size), one segment (free CPU):")
        sub("from vincent.learning_control.cumulative import child_main", "from vincent.learning_control.folded_cumulative import child_main_noise as child_main")
        sub('name="NATIVE_CUMULATIVE_CPU_V1"', 'name="NATIVE_FOLDED_NOISE_CPU_V1"')
        sub('prefix="vincent-cumulative-"', 'prefix="vincent-folded-noise-"')
    else:
        sub("# Cumulative native learning, one segment (free CPU):", "# Folded candidate (isolated chain directory), one segment of the cumulative recipe (free CPU):")
        sub("from vincent.learning_control.cumulative import child_main", "from vincent.learning_control.folded_cumulative import child_main")
        sub('name="NATIVE_CUMULATIVE_CPU_V1"', 'name="NATIVE_FOLDED_CUMULATIVE_CPU_V1"')
        sub('prefix="vincent-cumulative-"', 'prefix="vincent-folded-cumulative-"')
    for key, val in (("ARM", json.dumps(arm)), ("SEED", seed), ("EXPECT_STEP", expect), ("SEGMENT", segment)):
        s, n = re.subn(rf"^{key}=.*$", f"{key}={val}", s, flags=re.M)
        if n != 1:
            raise SystemExit(key)
    dirs = json.loads(re.search(r"^DIRS=(.*)$", s, re.M).group(1))
    rows = []
    for d in dirs:
        for f in Path(d).glob("*.py"):
            b = f.read_bytes()
            rows.append((f.as_posix(), hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()))
    rows.sort()
    digest = hashlib.sha256("\n".join(p + " " + h for p, h in rows).encode()).hexdigest()
    s = re.sub(r"^SOURCE_FILES=\d+$", f"SOURCE_FILES={len(rows)}", s, flags=re.M)
    s = re.sub(r'^SOURCE_DIGEST="[0-9a-f]+"$', f'SOURCE_DIGEST="{digest}"', s, flags=re.M)
    compile(s.replace("# MAGIC", "#"), out_path, "exec")
    Path(out_path).write_text(s)
    print(len(rows), digest, hashlib.sha256(s.encode()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), len(sys.argv) > 5 and sys.argv[5] == "noise")
