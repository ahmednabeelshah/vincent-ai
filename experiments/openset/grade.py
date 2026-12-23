"""Grade model written code inside the container sandbox: one fresh container per reply, each running OpenSet's own bench/evaluate.py on a
directory that holds only that reply. A container that does not return exactly its own verdict counts as a failure.

    python3 experiments/openset/grade.py <openset checkout>/bench <results dir> > <results dir>/graded.jsonl"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vincent.security import container_jail                          # noqa: E402


def grade_one(bench: Path, reply: Path, runner=container_jail.run) -> dict:
    arm, pid = reply.parent.name, reply.name[:-len(".r0.txt")]
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d, "outputs", arm)
        dst.mkdir(parents=True)
        shutil.copyfile(reply, dst / reply.name)
        r = runner(Path(d), ["python", "/bench/evaluate.py", "/bench/problems_q160.jsonl", "/w"], timeout=60, mounts={str(bench.resolve()): "/bench"},
                   memory="3g")
    try:
        lines = [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
        if r.ok and len(lines) == 1 and lines[0]["arm"] == arm and lines[0]["prompt_id"] == pid:
            return lines[0]
    except (ValueError, KeyError, TypeError):
        pass
    why = "sandbox: no clean verdict"
    return {"arm": arm, "prompt_id": pid, "pass": False, "err": why, "pass_raw": False, "err_raw": why}


def main(argv=None) -> None:
    bench, results = (Path(x) for x in (argv or sys.argv[1:]))
    replies = sorted(results.glob("outputs/*/*.r0.txt"))
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(lambda p: grade_one(bench, p), replies):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
