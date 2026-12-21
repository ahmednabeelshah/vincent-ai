"""Condense lowmem_verification.json into a short markdown report (used for the CI receipt comment)."""
import json
import sys

d = json.load(open(sys.argv[1]))
out = [f"fixture: {d['fixture']}", f"threads {d['threads']}, batch {d['bs']}, sequence {d['seq']}", "", "saved for backward (GiB, unique storages):"]
for p in d["profile"]:
    out.append(f"* mode {p['mode']}: dequantized frozen weights {p['saved_GiB'].get('dequantized_frozen_weight_fp32', 0)} ({p['saved_count'].get('dequantized_frozen_weight_fp32', 0)} tensors), other {p['saved_GiB'].get('activation_or_other', 0)}, total {p['total_saved_GiB']}")
out += ["", "parity against the unmodified full batch step (same weights, same batch):", "| micro | aux | branch | loss abs diff | grad rel L2 | grad max abs diff | cosine | param max abs diff after step |", "|---|---|---|---|---|---|---|---|"]
for r in d["parity"]:
    g = r["grad"]
    out.append(f"| {r['micro_bs']} | {r['aux_mode']} | {r['branch_mode']} | {r['loss_abs_diff']:.2e} | {g['rel_l2']:.2e} | {g['max_abs_diff']:.2e} | {g['cosine']:.12f} | {r['param_after_step_max_abs_diff']:.2e} |")
out += ["", "peak process RSS and seconds per optimizer step (fresh process each):", "| variant | micro | peak RSS GiB | step seconds |", "|---|---|---|---|"]
for m in d["measure"]:
    out.append(f"| {m.get('branch_mode')} | {m.get('micro_bs')} | {m.get('peak_rss_GiB')} | {m.get('step_seconds')} |" if "error" not in m else f"| error | | | {m['error']} |")
print(chr(10).join(out))
