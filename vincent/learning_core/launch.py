"""Run a list of arm configs with bounded parallelism (one CPU thread each). Skips finished arms."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def launch(cfgs, outdir: Path, parallel: int = 4, python: str = sys.executable) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    pending = []
    for cfg in cfgs:
        out = outdir / f"{cfg['name']}.json"
        if out.exists():
            continue
        (outdir / f"{cfg['name']}.cfg.json").write_text(json.dumps(cfg))
        pending.append((cfg["name"], outdir / f"{cfg['name']}.cfg.json", out))
    running = []
    while pending or running:
        running = [(n, p) for n, p in running if p.poll() is None]
        while pending and len(running) < parallel:
            n, c, o = pending.pop(0)
            log = open(outdir / f"{n}.log", "w")
            running.append((n, subprocess.Popen([python, "-m", "vincent.learning_core.run_arm", str(c), str(o)],
                                                stdout=log, stderr=subprocess.STDOUT)))
        time.sleep(5)


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    launch(spec["cfgs"], Path(sys.argv[2]), spec.get("parallel", 4))
