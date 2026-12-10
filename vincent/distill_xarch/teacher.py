"""Teacher runner: generates with a real Hugging Face causal LM and records outputs, per-token log-probabilities,
top-k next-token distributions and provenance. Nothing here synthesises a teacher output."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .provenance import (GenerationSpec, ProvenanceError, TeacherRecord, TeacherRegistry, TeacherScores)


@dataclass
class DistillItem:
    """Duck-type compatible with ``vincent.quant.tasks.Item`` (id, family, split, prompt, answer, reference)."""
    id: str
    family: str
    split: str
    prompt: str
    answer: str
    reference: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


def render_chat_prompt(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return prompt


def _special_ids(tok: Any) -> set:
    return {i for i in (tok.pad_token_id, tok.eos_token_id, tok.bos_token_id) if i is not None}


class HFTeacher:
    """A frozen, registered teacher. ``generate`` returns sealed :class:`TeacherRecord` objects."""

    def __init__(self, teacher_id: str, model: Any, tokenizer: Any, registry: TeacherRegistry, *,
                 checkpoint_path: Any = None, render=None, device: str = "cpu", meta: Optional[Dict[str, Any]] = None):
        self.id, self.model, self.tok, self.registry, self.device = teacher_id, model.to(device), tokenizer, registry, device
        self.render = render or (lambda p: render_chat_prompt(tokenizer, p))
        self.reg = registry.register(teacher_id, model, tokenizer, checkpoint_path=checkpoint_path, meta=meta)
        self.reg.runner = self

    # ---- scoring
    @torch.no_grad()
    def _score_batch(self, pairs: Sequence[Tuple[List[int], List[int]]], topk: int = 0, hidden: bool = False):
        """Teacher-forced pass over (prompt_ids, response_ids). Returns per pair: response-token logprobs,
        top-k ids / logprobs at each response position and (optionally) last-layer hidden states after each
        response token."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        L = max(len(p) + len(r) for p, r in pairs)
        ids = torch.full((len(pairs), L), pad, dtype=torch.long)
        att = torch.zeros((len(pairs), L), dtype=torch.long)
        for i, (p, r) in enumerate(pairs):
            seq = list(p) + list(r)
            ids[i, :len(seq)] = torch.tensor(seq)
            att[i, :len(seq)] = 1
        out = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device), output_hidden_states=hidden)
        logp = torch.log_softmax(out.logits.float(), -1).cpu()
        res = []
        for i, (p, r) in enumerate(pairs):
            n, P = len(r), len(p)
            pos = torch.arange(P - 1, P - 1 + n)
            lp_rows = logp[i, pos]                                         # predicts r[j]
            tok_lp = lp_rows.gather(-1, torch.tensor(r, dtype=torch.long).view(-1, 1)).squeeze(-1) if n else torch.zeros(0)
            k = min(topk, lp_rows.shape[-1])
            tk = lp_rows.topk(k, -1) if (k and n) else None
            h = out.hidden_states[-1][i, P:P + n].float().cpu() if hidden else None
            res.append({"logprobs": tok_lp.tolist(),
                        "topk_ids": tk.indices.tolist() if tk is not None else [[] for _ in range(n)],
                        "topk_logprobs": tk.values.tolist() if tk is not None else [[] for _ in range(n)],
                        "hidden": h})
        return res

    def prompt_ids(self, prompt_text: str) -> List[int]:
        return self.tok(prompt_text, add_special_tokens=False).input_ids

    def canonical(self, response: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        enc = self.tok(response, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc.input_ids), [tuple(o) for o in enc.offset_mapping]

    def canonical_scores(self, prompt_text: str, response: str, topk: int) -> TeacherScores:
        ids, offs = self.canonical(response)
        sc = self._score_batch([(self.prompt_ids(prompt_text), ids)], topk=topk)[0]
        return TeacherScores(ids, offs, sc["logprobs"], sc["topk_ids"], sc["topk_logprobs"])

    @torch.no_grad()
    def hidden_states(self, prompt_text: str, response: str) -> torch.Tensor:
        """[n_canonical_response_tokens, H] last-layer states (state after consuming each response token)."""
        ids, _ = self.canonical(response)
        return self._score_batch([(self.prompt_ids(prompt_text), ids)], hidden=True)[0]["hidden"]

    def rescore_diff(self, rec: TeacherRecord) -> float:
        """Max |logprob difference| between the record and a fresh pass of this teacher (both views)."""
        gen = self._score_batch([(self.prompt_ids(rec.prompt_text), rec.gen_token_ids)])[0]["logprobs"]
        can = self.canonical_scores(rec.prompt_text, rec.response, 0)
        if can.token_ids != rec.scores.token_ids or len(gen) != len(rec.gen_logprobs):
            return float("inf")
        d = [abs(a - b) for a, b in zip(gen, rec.gen_logprobs)] + [abs(a - b) for a, b in zip(can.logprobs, rec.scores.logprobs)]
        return max(d, default=0.0)

    # ---- generation
    @torch.no_grad()
    def generate(self, items: Sequence[Any], spec: GenerationSpec, batch_size: int = 32) -> List[TeacherRecord]:
        self.registry.check_live(self.id)
        tok, specials = self.tok, _special_ids(self.tok)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        records: List[TeacherRecord] = []
        for b0 in range(0, len(items), batch_size):
            batch = list(items[b0:b0 + batch_size])
            texts = [self.render(it.prompt) for it in batch]
            pids = [self.prompt_ids(t) for t in texts]
            L = max(len(p) for p in pids)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for i, p in enumerate(pids):                                    # left padding for generation
                ids[i, L - len(p):] = torch.tensor(p)
                att[i, L - len(p):] = 1
            torch.manual_seed(spec.seed * 1_000_003 + b0)
            kw = dict(max_new_tokens=spec.max_new_tokens, do_sample=spec.do_sample, num_return_sequences=spec.num_samples,
                      pad_token_id=pad, eos_token_id=tok.eos_token_id)
            if spec.do_sample:
                kw.update(temperature=spec.temperature, top_p=spec.top_p, top_k=spec.top_k or None)
            out = self.model.generate(input_ids=ids.to(self.device), attention_mask=att.to(self.device), **kw).cpu()
            gens = []
            for row in range(out.shape[0]):
                i, s = divmod(row, spec.num_samples)
                g = out[row, L:].tolist()
                if tok.eos_token_id in g:
                    g = g[:g.index(tok.eos_token_id) + 1]
                else:
                    g = [t for t in g if t != pad] if pad != tok.eos_token_id else g
                gens.append((i, s, g))
            prov = self.registry.provenance(self.id, spec)
            gen_sc = self._score_batch([(pids[i], g) for i, _, g in gens])
            for (i, s, g), gsc in zip(gens, gen_sc):
                it = batch[i]
                response = tok.decode([t for t in g if t not in specials], skip_special_tokens=True)
                scores = self.canonical_scores(texts[i], response, spec.topk_logprobs)
                rec = TeacherRecord(item_id=str(it.id), family=str(it.family), prompt=it.prompt, prompt_text=texts[i],
                                    response=response, sample_index=s, gen_token_ids=g, gen_logprobs=gsc["logprobs"],
                                    scores=scores, provenance=replace(prov, generation=dict(prov.generation),
                                                                                    software=dict(prov.software)))
                if tok.decode(scores.token_ids) != response:
                    raise ProvenanceError("non_roundtrip_tokenizer", "canonical tokenization does not decode to the response")
                records.append(rec.seal(self.registry.signing_key))
        return records
