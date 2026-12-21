"""Full size verification of the low memory step on the real VincentNativeLM class with the full 27 bank, 56 block topology and random weights.
No private checkpoint, no network, CPU only. Subcommands: profile, parity, measure, all. Output is JSON."""
import argparse
import json
import subprocess
import sys

import torch

from experiments.v9b_r3.cpu_inference_bench import build_bench_model
from vincent.learning_control import lowmem_verify as V
from vincent.learning_control import mechanisms as M


def build():
    model, _ = build_bench_model(scale=1.0, max_seq_len=512)
    return M.ControlLM(model, ()), model.vocab_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "parity", "measure", "all"])
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--micro", type=int, default=0, help="0 = unmodified reference step")
    ap.add_argument("--mode", default="recompute")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.cmd == "measure":
        ctl, vocab = build()
        print(json.dumps(V.measure_step(ctl, a.bs, a.seq, vocab, micro_bs=a.micro or None, branch_mode=a.mode)))
        return
    if a.cmd == "profile":
        ctl, vocab = build()
        V.make_trainable(ctl)
        x, y, _, _, _ = V.make_batch(a.bs, a.seq, vocab, 0)
        print(json.dumps([V.saved_profile(ctl, x, y, m) for m in ("off", "recompute", "checkpoint")]))
        return
    if a.cmd == "parity":
        ctl, vocab = build()
        out = [V.parity(ctl, a.bs, a.seq, vocab, micro_bs=m, aux_mode=ax, branch_mode=bm, choice_aux=0.5)
               for m, ax, bm in ((1, "exact", "recompute"), (2, "exact", "recompute"), (2, "local", "recompute"), (2, "exact", "checkpoint"))]
        print(json.dumps(out))
        return
    res = {"fixture": "build_bench_model(scale=1.0): real VincentNativeLM, 27 banks, 56 expansion blocks, random weights", "threads": torch.get_num_threads(), "bs": a.bs, "seq": a.seq}
    py = sys.executable
    def sub(*args):
        p = subprocess.run([py, __file__, *args, "--bs", str(a.bs), "--seq", str(a.seq)] + (["--threads", str(a.threads)] if a.threads else []), capture_output=True, text=True)
        if p.returncode:
            return {"error": p.stderr[-500:]}
        return json.loads(p.stdout.strip().splitlines()[-1])
    res["profile"] = sub("profile")
    res["parity"] = sub("parity")
    res["measure"] = [sub("measure", "--micro", str(m), "--mode", md) for m, md in ((0, "off"), (4, "recompute"), (2, "recompute"), (1, "recompute"), (4, "checkpoint"), (2, "checkpoint"))]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
