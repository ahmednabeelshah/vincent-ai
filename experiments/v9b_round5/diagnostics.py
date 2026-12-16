"""Aggregate causal ablations, representation probes and generated decisions."""
from collections import defaultdict
from itertools import combinations

import torch
from torch.nn import functional as F

from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest
from experiments.v9b_r3.cpu_inference_acceleration import AblationCache
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
from .learning import margin, rival


@torch.inference_mode()
def probe(m, row, *, pairs=1, check=lambda: None):
    """Freeze the target/foil pair across interventions. No gain mutations."""
    require(0 <= pairs <= 36, 'invalid pair budget')
    m.eval()
    x = torch.tensor([row.ids])
    pos = slice(row.answer - 1, row.end - 1)
    target = x[0, row.answer:row.end]
    cache = AblationCache(m, x)
    z = cache.baseline['logits'][0, pos]
    foil = rival(z, target)

    def gap(scores):
        return float(margin(scores[0, pos], target, foil).mean())

    full = gap(cache.baseline['logits'])
    layers, banks, blocks, interactions = [], [], [], []
    for li, layer in enumerate(m.layers):
        h = cache.layer_out[li]
        lens = m.lm_head(m.final_norm(h))
        s = h[0, :row.end-1]
        singular = torch.linalg.svdvals(s - s.mean(0))
        energy = singular.square()
        rank = float(energy.sum().square() / energy.square().sum().clamp_min(1e-30))
        gate = cache.gates[li][0, pos]
        layers.append(dict(depth=li, readout_margin=gap(lens), participation_rank=rank,
                           tokens=len(s), saturated_fraction=float((gate.max(1).values > .99).float().mean()),
                           readout_hits=int((lens[0, pos].argmax(-1) == target).sum())))
        impacts = []
        vectors = []
        for pi, peer in enumerate(layer.peers):
            check()
            value = cache.peer_out[li, pi][0, pos]
            weighted = gate[:, pi:pi+1] * value
            vectors.append(weighted.flatten())
            effect = full - gap(cache.run(omit_peer=peer.repo)['logits'])
            impacts.append(effect)
            banks.append(dict(depth=li, index=pi, margin_effect=effect,
                              effective_norm=float(weighted.norm()), gate=float(gate[:, pi].mean())))
            for j, component in enumerate(cache.bank_parts[li, pi][1]):
                check()
                norm = float((component[0, pos] * peer.gains[j] * gate[:, pi:pi+1]).norm())
                blocks.append(dict(depth=li, bank=pi, block=j, effective_norm=norm,
                                   margin_effect=full - gap(cache.run(mute=(peer.repo,j))['logits'])))
        v = F.normalize(torch.stack(vectors), dim=1)
        sim = v @ v.T
        for i in range(len(v)):
            banks[-len(v)+i].update(max_other_cosine=max(float(sim[i,j]) for j in range(len(v)) if j!=i))
        # Prioritize opposing directions. Preserve the native sum order.
        order = sorted(combinations(range(len(v)), 2), key=lambda ij: float(sim[ij]))
        for i,j in order[:pairs]:
            check()
            mixed = torch.zeros_like(cache.normed[li])
            for k in range(len(v)):
                if k not in (i, j):
                    mixed = mixed + cache.gates[li][..., k:k+1] * cache.peer_out[li, k]
            state = cache.post_attn[li] + mixed
            for later in m.layers[li+1:]:
                state = later(state)[0]
            both = gap(m.lm_head(m.final_norm(state)))
            interactions.append(dict(depth=li, pair=[i,j], cosine=float(sim[i,j]),
                                     interaction=impacts[i]+impacts[j]-full+both))
    return dict(margin=full, answer_positions=len(target), layers=layers, banks=banks,
                blocks=blocks, interactions=interactions,
                zero_paths=sum(b['effective_norm']==0 for b in banks+blocks),
                redundant_pairs_flagged_banks=sum(b['max_other_cosine']>.99 for b in banks),
                helpful_banks=sum(b['margin_effect']>0 for b in banks),
                harmful_banks=sum(b['margin_effect']<0 for b in banks))


def prompts_for(tok, rows):
    out = []
    for row in rows:
        text = tok.decode(row.ids[:row.prompt], skip_special_tokens=True)
        ids = tok.encode(tok.render_chat([dict(role='user', content=text)], add_generation_prompt=True))
        require(tuple(ids) == row.ids[:row.prompt], 'generation prefix drift')
        out.append(text)
    return out


@torch.inference_mode()
def evaluate(model, tok, rows, budget, check=lambda: None, decode=batch_greedy):
    """Only internal validation. No references are supplied to the decoder."""
    require(rows and all(r.split == 'validation' for r in rows), 'validation rows only')
    model.eval()
    prompts = prompts_for(tok, rows)
    generated = decode(model, tok, prompts, max_new_tokens=budget, batch_size=3, progress_check=check)
    drift = False
    if decode is not batch_greedy:
        # Screening is a sample. A changed student may leave its agreement
        # region. Only reference tokens can authorize a checkpoint.
        reference = batch_greedy(model,tok,prompts,max_new_tokens=budget,
                                 batch_size=3,progress_check=check)
        drift = reference != generated
        if drift:
            generated = reference
    correct, hits, tokens, ce, parsed = [], 0, 0, 0., 0
    domains = defaultdict(list)
    for row, out in zip(rows, generated, strict=True):
        check()
        expected = tok.decode(row.ids[row.prompt:row.end])
        guess = out['generated_text']
        value = numeric_answer(expected)
        ok = (numeric_answer(guess) == value if value is not None else guess.strip() == expected.strip())
        parsed += int(numeric_answer(guess) is not None)
        correct.append(ok)
        domains[row.domain].append(ok)
        x = torch.tensor([row.ids])
        z = model(x)['logits'][0, row.prompt-1:row.end-1]
        truth = x[0, row.prompt:row.end]
        ce += float(F.cross_entropy(z, truth, reduction='sum'))
        hits += int((z.argmax(-1) == truth).sum())
        tokens += len(truth)
    return dict(correct=sum(correct), n=len(rows), bits=correct, parsed=parsed,
                reference_fallback=drift,
                weak={k:1-sum(v)/len(v) for k,v in sorted(domains.items())},
                token_ce=ce/tokens, hits=hits, tokens=tokens,
                generated_hash=digest([o['generated_ids'] for o in generated]))


def paired(old, new):
    a, b = old['bits'], new['bits']
    return dict(wins=sum(y and not x for x,y in zip(a,b,strict=True)),
                losses=sum(x and not y for x,y in zip(a,b,strict=True)))
