"""Markdown report template. Always states the evidence level; never claims frontier equivalence."""
from __future__ import annotations

from typing import Any, Dict

DISCLAIMER = ("No claim of frontier-model equivalence is made or implied. Suites are small, synthetic and seeded; "
              "scores are only comparable across runs of the same suite version, seed policy and decoding parameters.")


def _f(v) -> str:
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render(report: Dict[str, Any]) -> str:
    m, s, ev = report["manifest"], report["summary"], report["evidence"]
    b = m["backend"]
    lines = ["# Vincent evalsuite report", "",
             f"**Evidence level {ev['level']}.** {ev['statement']}", "", DISCLAIMER, "",
             f"- backend: `{b['id']}` ({b['kind']}; model={b.get('model')}, revision={b.get('revision') or '-'})",
             f"- label: {b.get('label') or '-'}",
             f"- decoding: `{b.get('decoding')}`",
             f"- suite version {m['suite_version']}, seed {m['seed']}, n/suite {m['n_per_suite']}, samples {m['samples']}, "
             f"source {m['source']}, git {m.get('git_commit') or '-'}",
             f"- complete: {report['complete']} ({report['units_done']}/{report['units_total']} units)"
             + (f", stopped: {report['stopped']}" if report.get("stopped") else ""), "",
             "| suite | n | accuracy | Wilson 95% | bootstrap 95% | skipped | tokens/item | correct per 1k tok |",
             "|---|---|---|---|---|---|---|---|"]
    for name, blk in s["suites"].items():
        lines.append(f"| {name} | {blk['n']} | {_f(blk['accuracy'])} | {blk['wilson95']} | {blk['bootstrap95']} | "
                     f"{blk['skipped']} | {blk['tokens_per_item']} | {_f(blk['correct_per_1k_tokens'])} |")
    o = s["overall"]
    lines.append(f"| **overall** | {o['n']} | {_f(o['accuracy'])} | {o['wilson95']} | {o['bootstrap95']} | | | "
                 f"{_f(o['correct_per_1k_tokens'])} |")
    cal = s["suites"].get("calibration", {})
    if cal:
        lines += ["", "## Calibration", f"- stated confidence: {cal.get('stated_confidence')} "
                  f"(coverage {cal.get('confidence_coverage')})"]
    for name, blk in s["suites"].items():
        if blk.get("sample_agreement_calibration"):
            lines.append(f"- sample agreement ({name}): {blk['sample_agreement_calibration']}")
    if "factual" in s["suites"]:
        lines += ["", "## Factual reliability (abstain-or-correct)", f"- {s['suites']['factual']['factual']}"]
    c = report.get("contamination")
    if c:
        ng = c["ngram"]
        lines += ["", "## Contamination", f"- 8-gram containment vs `{ng['corpus']}` ({ng['corpus_rows']} rows): "
                  + ", ".join(f"{k}: mean {v['mean']}, max {v['max']}, flagged {v['flagged']}/{v['n']}"
                              for k, v in ng["suites"].items()),
                  f"- canary found in corpus: {c['canary_in_corpus'] or 'no'}",
                  f"- fixed-fixture suites (not regenerated per seed): {c['fixed_fixture_suites'] or 'none'}",
                  "- perturbation gap: `python -m vincent.evalsuite perturb ...` (frozen vs regenerated instances)"]
    lines += ["", f"<!-- {report['canary']} -->", ""]
    return "\n".join(lines)
