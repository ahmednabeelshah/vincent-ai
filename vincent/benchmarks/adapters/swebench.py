"""SWE-bench Lite / Verified (Jimenez et al., 2024): resolve real GitHub issues with a patch.

Scoring a patch requires the OFFICIAL harness (``pip install swebench``) and a docker daemon: for every instance the
harness builds an image with the repository at ``base_commit``, applies the model patch and the hidden ``test_patch``,
runs the FAIL_TO_PASS and PASS_TO_PASS tests, and marks the instance *resolved* iff all of them pass. This module does
not imitate that - without docker, ``score_sample`` raises ``CapabilityError`` and the runner reports the benchmark as
SKIPPED (never as 0 and never as a score).

What IS implemented and testable without docker: loading the official schema, prompt construction (the dataset's
pre-built ``text`` field from the ``*_oracle`` / ``*_bm25_*`` variants when present, else issue-only), patch extraction
and structural validation, writing the predictions JSONL the harness consumes, building the harness command line,
running it when capabilities exist, and parsing its report into % resolved.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Capability, CapabilityError, Request, docker_capability
from ..io import maybe_json

HF_NAMES = {"lite": "princeton-nlp/SWE-bench_Lite", "verified": "princeton-nlp/SWE-bench_Verified"}


def extract_patch(text: str) -> str:
    """Prefer a ```diff / ```patch block, else the text from the first 'diff --git' / '--- a/' line."""
    blocks = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", text, re.S)
    for b in blocks:
        if re.search(r"^(diff --git|--- )", b, re.M):
            return b.strip("\n") + "\n"
    m = re.search(r"^(diff --git .*|--- a/.*)$", text, re.M)
    return (text[m.start():].strip("\n") + "\n") if m else ""


def validate_patch(patch: str) -> Dict[str, Any]:
    """Structural check of a unified diff: file headers, hunk headers, and hunk line counts consistent with headers."""
    files = re.findall(r"^\+\+\+ (?:b/)?(\S+)", patch, re.M)
    hunks = list(re.finditer(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@.*$", patch, re.M))
    problems: List[str] = []
    if not files:
        problems.append("no +++ file header")
    if not hunks:
        problems.append("no @@ hunk header")
    for i, h in enumerate(hunks):
        old_n, new_n = int(h.group(1) or 1), int(h.group(2) or 1)
        end = hunks[i + 1].start() if i + 1 < len(hunks) else len(patch)
        body = patch[h.end() + 1:end]
        body = re.split(r"^diff --git ", body, flags=re.M)[0]
        lines = [l for l in body.split("\n") if l and not l.startswith(("--- ", "+++ ", "\\"))]
        o = sum(1 for l in lines if l[0] in " -")
        n = sum(1 for l in lines if l[0] in " +")
        if (o, n) != (old_n, new_n):
            problems.append(f"hunk {i}: header says -{old_n}/+{new_n}, body has -{o}/+{n}")
    return {"ok": not problems, "files": files, "n_hunks": len(hunks), "problems": problems}


class SWEBench(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="swebench", full_name="SWE-bench Lite / Verified", source="princeton-nlp/SWE-bench_Lite; princeton-nlp/SWE-bench_Verified",
        split="test", n_items="300 (Lite) / 500 (Verified)", primary_metric="resolved", metrics=("resolved",),
        prompt_format="issue + (optionally) retrieved/oracle file contents from the dataset's `text` field (SWE-bench "
                      "*_oracle / *_bm25_13K variants); model returns a unified diff. Agentic scaffolds (SWE-agent, "
                      "OpenHands) are the common setting for strong numbers and are out of scope here",
        license="MIT", access="open", terms="Free use with citation; repositories retain their own licences.",
        canary="none published; issues/PRs are public GitHub history - contamination is likely for pre-cutoff instances",
        citation="Jimenez et al., 2024. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR.",
        execution="docker")

    def __init__(self, *a: Any, variant: str = "verified", **kw: Any):
        if variant not in HF_NAMES:
            raise ValueError(f"variant must be one of {sorted(HF_NAMES)}")
        self.variant = variant
        super().__init__(*a, **kw)

    def capability(self) -> Capability:
        return docker_capability()

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        return BenchmarkItem(str(r["instance_id"]), self.meta.name, r, r.get("patch", ""), subset=str(r.get("repo", "")),
                             meta={"FAIL_TO_PASS": maybe_json(r.get("FAIL_TO_PASS", "[]")),
                                   "PASS_TO_PASS": maybe_json(r.get("PASS_TO_PASS", "[]"))})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        r = item.raw
        if r.get("text"):
            return Request("generate", r["text"], max_new_tokens=4096)
        p = (f"You will be provided with an issue from the repository {r['repo']} at commit {r['base_commit']}.\n"
             f"<issue>\n{r['problem_statement'].strip()}\n</issue>\n")
        if r.get("hints_text"):
            p += f"<hints>\n{r['hints_text'].strip()}\n</hints>\n"
        p += ("Write a patch that resolves the issue. Respond with a single unified diff (git format, paths prefixed a/ "
              "and b/) inside a ```diff code block.")
        return Request("generate", p, max_new_tokens=4096)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        cap = self.capability()
        raise CapabilityError(f"SWE-bench requires the docker harness to score patches ({cap.reason}). Use "
                              "write_predictions() + run_harness() on a docker host, then score_from_report().")

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"```diff\n{item.raw['patch']}```"

    # ---- harness interface
    @staticmethod
    def write_predictions(path: Path, preds: Iterable[Dict[str, str]], model_name: str) -> Path:
        """``preds``: [{"instance_id", "text"}]; writes the harness's predictions JSONL (instance_id, model_name_or_path,
        model_patch) with the extracted patch."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps({"instance_id": p["instance_id"], "model_name_or_path": model_name,
                                    "model_patch": extract_patch(p["text"])}) + "\n")
        return path

    def harness_command(self, predictions_path: Path, run_id: str, max_workers: int = 8,
                        instance_ids: Optional[Sequence[str]] = None) -> List[str]:
        cmd = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", HF_NAMES[self.variant],
               "--predictions_path", str(predictions_path), "--max_workers", str(max_workers), "--run_id", run_id]
        if instance_ids:
            cmd += ["--instance_ids", *instance_ids]
        return cmd

    def run_harness(self, predictions_path: Path, run_id: str, **kw: Any) -> subprocess.CompletedProcess:
        cap = self.capability()
        if not cap.ok:
            raise CapabilityError(f"cannot run SWE-bench harness: {cap.reason}")
        return subprocess.run(self.harness_command(predictions_path, run_id, **kw), capture_output=True, text=True)

    @staticmethod
    def score_from_report(report_path: Path, instance_ids: Sequence[str]) -> Dict[str, Any]:
        """Parse the harness report (``<model>.<run_id>.json`` with ``resolved_ids``) into % resolved over the given
        instances (instances missing from the report count as unresolved, as on the leaderboard)."""
        rep = json.loads(Path(report_path).read_text())
        resolved = set(rep.get("resolved_ids", []))
        per = {i: float(i in resolved) for i in instance_ids}
        return {"resolved": sum(per.values()) / max(1, len(per)), "n": len(per), "per_instance": per,
                "error_ids": rep.get("error_ids", []), "empty_patch_ids": rep.get("empty_patch_ids", [])}
