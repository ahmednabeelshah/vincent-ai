"""Exercise the real production shell body, including GitHub output-file bytes."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".github/workflows/vincent-unified-experiment-queue.yml"

def run_probe(root, output):
    source = SOURCE.read_text()
    gate = source.split("        id: candidate-ready\n", 1)[1]
    shell = textwrap.dedent(gate.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0])
    candidate = root / "candidate"
    candidate.mkdir(exist_ok=True)
    patch = b"diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x = 0\n+x = 1\n"
    meta = {"status": "AWAITING_ISOLATED_TEST", "review_verdict": "PASS",
            "task_id": "offline-probe", "fingerprint": "b"*64, "base_sha": "a"*40,
            "changed_paths": ["src/a.py"], "patch_sha256": hashlib.sha256(patch).hexdigest()}
    env = dict(os.environ, EXPECTED_TASK_ID="offline-probe", GITHUB_OUTPUT=str(output))
    def invoke(expected):
        old = output.read_bytes() if output.exists() else b""
        subprocess.run(["bash", "-e", "-c", shell], cwd=root, env=env, check=True)
        actual = output.read_bytes()[len(old):]
        assert actual == (f"candidate_ready={str(expected).lower()}\nbase_sha=" +
                          ("a"*40 if expected else "") + "\n" + "candidate_digest=" +
                          (hashlib.sha256((candidate/"candidate.json").read_bytes()+b"\0"+patch).hexdigest()
                           if expected else "") + "\n").encode(), repr(actual)
    with tempfile.TemporaryDirectory() as tmp:
        # Use a separate output file so invalid test cases cannot overwrite the
        # final valid output consumed by the actual downstream Actions job.
        original = output
        output = Path(tmp) / "output"
        env["GITHUB_OUTPUT"] = str(output)
        invoke(False)  # missing artifact
        (candidate / "candidate.json").write_text(json.dumps(meta))
        (candidate / "candidate.patch").write_bytes(patch + b"corrupt")
        invoke(False)
        (candidate / "candidate.patch").write_bytes(patch)
        (candidate / "candidate.json").write_text(json.dumps(dict(meta, base_sha="a\nforged=true")))
        invoke(False)
        (candidate / "candidate.json").write_text(json.dumps(dict(meta, reviewer="PASS", review_verdict="FAIL")))
        invoke(False)
        (candidate / "candidate.json").write_text(json.dumps(meta))
        (candidate / "failure.json").write_text("{}")
        invoke(False)
        (candidate / "failure.json").unlink()
        output = original
        env["GITHUB_OUTPUT"] = str(output)
        invoke(True)

if __name__ == "__main__":
    run_probe(Path.cwd(), Path(os.environ["GITHUB_OUTPUT"]))
