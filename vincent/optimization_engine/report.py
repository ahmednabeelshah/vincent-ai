"""Consolidated Markdown report generator for the unified optimization engine."""

from __future__ import annotations

from typing import Any, Dict, List


def render_markdown_report(
    registry: Dict[str, Any],
    audit: Dict[str, Any],
    compat: Dict[str, Any],
    run_result: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Vincent AI - Unified Hardware Optimization & Intelligence Engine Report")
    lines.append("")
    lines.append(f"- Schema version: `{registry['schema_version']}`")
    lines.append(f"- Deduplicated methods: **{registry['deduplicated_method_count']}**")
    lines.append(
        f"- Mandatory 50-item checklist coverage: **{registry['mandatory_checklist_covered']}/{registry['mandatory_checklist_count']}**"
    )
    lines.append(f"- Sources audited: **{audit['inspected_sources_count']}/{audit['total_sources_audited']}** inspected (`blocked`: `{audit['blocked_or_unavailable_sources']}`)")
    lines.append(f"- Hardware backend (this run): `{run_result['hardware_profile']['backend']}` (`cpu_count={run_result['hardware_profile']['cpu_count']}`)")
    lines.append(f"- Completed stages: `{run_result['completed_stages']}`")
    lines.append(f"- Cache entries: `{run_result['cache_entries']}`")
    lines.append("")
    lines.append("## Recovered Named Acronyms")
    lines.append("")
    lines.append("| Acronym | Full Name | Method ID | Source |")
    lines.append("|---|---|---|---|")
    for acr, info in registry["named_acronyms"].items():
        lines.append(f"| `{acr}` | {info['full_name']} | `{info['method_id']}` | `{info['source']}` |")
    lines.append("")
    lines.append("## Classification Summary")
    lines.append("")
    for k, v in sorted(registry["classification_counts"].items()):
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    b = run_result.get("stage_results", {}).get("B", {})
    if b:
        lines.append("## Stage B Screening Summary")
        lines.append("")
        for k, v in sorted(b.get("summary_counts", {}).items()):
            lines.append(f"- `{k}`: {v}")
        lines.append("")
    lines.append("## Compatibility Matrix Summary")
    lines.append("")
    for k, v in sorted(compat.get("pair_relation_counts", {}).items()):
        lines.append(f"- `{k}`: {v} pairs")
    lines.append("")
    e = run_result.get("stage_results", {}).get("E", {})
    if e:
        lines.append("## Stage E Successive Halving - Top Stacks (for Databricks Stage F)")
        lines.append("")
        lines.append("| Stack | Score | Methods | Synergies | Overlaps |")
        lines.append("|---|---:|---|---:|---:|")
        for s in e.get("promoted_to_stage_f", []):
            lines.append(
                f"| `{s['stack_id']}` | {s['priority_score']} | `{', '.join(s['methods'])}` | {s['synergies']} | {s['overlaps']} |"
            )
        lines.append("")
        lines.append("> Speedups are never multiplied theoretically. Every promoted stack requires end-to-end 5-seed Databricks native validation.")
        lines.append("")
    g = run_result.get("stage_results", {}).get("G", {})
    if g:
        lines.append("## Stage G Analytical Scale Readiness (Stated Assumptions, Unmeasured)")
        lines.append("")
        lines.append("| Scale | INT8 (GB) | Ternary 1.58b (GB) | Dense Adam (GB) | Compressed 7B Opt (GB) | Dense DRAM Ceiling (tok/s) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for t in g.get("tiers", []):
            lines.append(
                f"| `{t['scale']}` | {t['int8_weights_gb']} | {t['ternary_1_58b_weights_gb']} | {t['dense_fp32_adam_gb']} | {t['compressed_7b_opt_gb']} | {t['dense_int8_dram_ceiling_tok_s']} |"
            )
        lines.append("")
    lines.append("## Execution Restrictions & Next Steps")
    lines.append("")
    lines.append("- Strict INR 0 additional spend; zero GPU/paid resources invoked.")
    lines.append("- Private checkpoint repository `ahmednabeelshah/vincent-checkpoints` is NOT accessed here; Stage C and F remain ready for ChatGPT's authorized Databricks CPU run via `notebooks/research/cpu_unified_optimization_engine_v1.py`.")
    lines.append("- Never claim complete coverage for uninspected private sources.")
    lines.append("")
    return "\n".join(lines)
