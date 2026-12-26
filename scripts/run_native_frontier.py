"""Run a bounded CPU-native trial cycle or emit a Databricks MCP job spec."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vincent.optimization_engine.native_frontier import (
    FOUR_SOURCE_CANDIDATE_VOLUME_PATH,
    NativeQueue,
    build_databricks_job_spec,
    cycle,
    digest,
    file_digest,
    load_panels,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--panels-sha", required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--submission", type=Path, help="JSON list of external AI hypotheses")
    p.add_argument("--replenish", type=int, default=100)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--verified-free-cpu", action="store_true", required=True)
    p.add_argument(
        "--emit-databricks-spec",
        action="store_true",
        help="Emit declarative Databricks job spec JSON without executing locally or remotely",
    )
    a = p.parse_args()

    if a.emit_databricks_spec:
        spec = build_databricks_job_spec(
            manifest_sha=a.manifest_sha,
            panels_path=str(a.panels),
            panels_sha=a.panels_sha,
            state_volume_path=str(a.state),
            candidate_volume_path=str(a.checkpoint) or FOUR_SOURCE_CANDIDATE_VOLUME_PATH,
            seconds=a.seconds,
            cpu_threads=a.cpu_threads,
        )
        print(json.dumps(spec, indent=2, sort_keys=True))
        return

    ckpt = a.checkpoint.resolve()
    state = a.state.resolve()
    if ckpt == state or ckpt in state.parents:
        p.error("state must be outside immutable checkpoint")
    if file_digest(ckpt / "provenance_manifest.json") != a.manifest_sha:
        p.error("checkpoint manifest mismatch")
    panels = load_panels(a.panels, a.panels_sha)
    identity = digest(["native-frontier-v2", a.manifest_sha, a.panels_sha])
    q = NativeQueue(state, identity)
    submission_receipt = None
    if a.submission:
        raw = json.loads(a.submission.read_text())
        if not isinstance(raw, list):
            p.error("submission file must be a JSON array")
        submission_receipt = q.submit_bulk(raw)
    added = q.replenish(a.replenish)
    out = cycle(q, ckpt, a.manifest_sha, panels, seconds=a.seconds, cpu_threads=a.cpu_threads)
    if submission_receipt is not None:
        out["bulk_submission"] = submission_receipt
    out["replenished"] = added
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
