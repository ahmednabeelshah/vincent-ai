"""Free generation, paired accounting and route interventions. No reference suffix."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import torch
from experiments.v9b_learn.native import TOK, END, ZERO, fingerprint
from experiments.v9b_next.common import check, cpu, digest
from . import parents, skills
from .fusion import Route, run
from .worlds import panel, subset, fold


@lru_cache(65000)
def encode(prompt):
    return TOK.encode(TOK.render_chat([dict(role='user', content=prompt)],
                                      add_generation_prompt=True))


@torch.inference_mode()
def decode(m, prompts, cfg, forward=run, batch_size=128):
    check(not m.training and batch_size % 2 == 0, 'evaluation')
    raw, work = [], 0
    for i in range(0, len(prompts), batch_size):
        x = torch.tensor([encode(p) for p in prompts[i:i+batch_size]])
        for _ in range(2):
            out = forward(m, x, TOK.pad_token_id, cfg)
            logits = out['logits'][:, -1]
            check(torch.isfinite(logits).all(), 'nonfinite response')
            x = torch.cat((x, logits.argmax(-1, keepdim=True)), 1)
            work += out['work']
        raw.extend(x[:, -2:].tolist())
    return raw, work


def grade(m, rows, cfg=Route(), forward=run):
    start = time.perf_counter()
    raw, work = decode(m, [r.prompt for r in rows], cfg, forward)
    seconds = time.perf_counter()-start
    check(len(raw) == len(rows) and len(rows) % 2 == 0 and all(
        a.group == b.group and a.answer != b.answer for a,b in zip(rows[::2], rows[1::2])),
        'coverage')
    good = [v == [r.answer+ZERO, END] for v, r in zip(raw, rows)]
    pair = [a and b for a, b in zip(good[::2], good[1::2])]
    return dict(n=len(rows), correct=sum(good), pairs=sum(pair), raw=digest(raw),
                stop=sum(v[1] == END for v in raw), mask=''.join(str(int(v)) for v in good),
                domains=dict(Counter(r.domain for v,r in zip(good, rows) if v)),
                domain_pairs=dict(Counter(r.domain for v,r in zip(pair, rows[::2]) if v)),
                seconds=seconds, bank_tokens=work)


def lost(before, after):
    a, b = before['mask'], after['mask']
    check(len(a) == len(b) == before['n'] == after['n'] and
          set(a+b) <= {'0','1'}, 'retention length or grade')
    return sum(x == '1' and y == '0' for x,y in zip(a,b))


def diagnose(m, rows, cfg, forward=run):
    outputs = {}
    for k in ('intact', 'self', 'exchange', 'uniform', 'rotate'):
        g = grade(m, rows, replace(cfg, intervention=k), forward)
        outputs[k] = {name: g[name] for name in ('raw', 'correct', 'pairs', 'n', 'seconds')}
    check(outputs['intact']['raw'] == outputs['self']['raw'], 'sham drift')
    return outputs


def assess(root, seed, arm):
    f = fold(seed)
    m = parents.load(root, seed) if arm == 'parent' else skills.load(root, seed, arm)
    state = fingerprint(m)
    result = {k: grade(m, panel(k, f)) for k in ('old','single')}
    result['direct_transfer'] = grade(m, subset('joint', f))
    result['routes'] = diagnose(m, subset('single', f, 4), Route())
    check(state == fingerprint(m), 'intervention leaked')
    result.update(seed=seed, arm=arm, state=state)
    with (root/f'grade-{seed}-{arm}.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False)
    before = json.loads((root/f'bind-{seed}-cross.json').read_text())['old']
    print(seed, arm, result['single']['correct'], result['single']['pairs'],
          result['old']['correct'], lost(before, result['old']), flush=True)


if __name__ == '__main__':
    cpu()
    assess(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
