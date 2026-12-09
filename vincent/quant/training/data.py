"""Chat JSONL data for quant SFT: assistant-only encoding, deterministic order, disjoint train/validation/test splits
with a test-access guard, and a family-balanced easy->hard curriculum with replay.

Row format (one JSON object per line): {"messages": [{"role": "system"|"user"|"assistant", "content": str}, ...],
optional "id", "family", "difficulty" (number, higher = harder), "split"}.

  load_chat_jsonl / dataset_sha256   strict loader (roles, at least one assistant turn) + canonical content digest
  encode_chat                        token ids + labels (-100 everywhere except assistant turns, incl. end-of-turn/EOS);
                                     the chat template is rendered incrementally and every assistant boundary is checked
                                     to be a token-prefix of the full rendering (raises ChatTemplateMismatch, no guess)
  to_row                             (ids, loss_mask) in vincent.training.efficiency's Row format (packing-compatible)
  deterministic_order                seed-keyed SHA-256 order (independent of PYTHONHASHSEED and input order)
  make_splits / SplitGuard           hash-assigned, family-stratified, content-disjoint splits; reading .test before
                                     finalize_selection() is recorded as test_accessed=True (cannot be faked by callers)
  curriculum_order                   difficulty buckets easy -> hard, round-robin over families inside a phase, a replay
                                     fraction of earlier buckets mixed into later phases
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ROLES = ("system", "user", "assistant")
IGNORE = -100


class ChatFormatError(ValueError):
    pass


class ChatTemplateMismatch(ValueError):
    pass


class SequenceTooLong(ValueError):
    pass


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def validate_row(row: Dict[str, Any], where: str = "row") -> Dict[str, Any]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ChatFormatError(f"{where}: 'messages' must be a non-empty list")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise ChatFormatError(f"{where}: message {i} needs role in {ROLES} and string content")
    if not any(m["role"] == "assistant" for m in msgs):
        raise ChatFormatError(f"{where}: no assistant turn (nothing to train on)")
    return row


def load_chat_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    rows = []
    p = Path(path)
    text = (gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()).decode("utf-8")
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            rows.append(validate_row(json.loads(line), f"{path}:{n}"))
    return rows


def rows_from_eval_set(path: Path | str) -> List[Dict[str, Any]]:
    """Chat rows for a frozen vincent.quant.evaluation set (items.jsonl). For the SplitGuard's test commitment and
    disjointness checks ONLY -- never pass these rows to a trainer."""
    rows = []
    for n, line in enumerate((Path(path) / "items.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            it = json.loads(line)["item"]
            rows.append(validate_row({"id": it["id"], "family": it.get("family"), "eval_only": True,
                                      "messages": [{"role": "user", "content": it["prompt"]},
                                                   {"role": "assistant", "content": f"ANSWER: {it['answer']}"}]},
                                     f"{path}:{n}"))
    return rows


def row_id(row: Dict[str, Any]) -> str:
    """Stable id: the row's own id, else a digest of its messages."""
    return str(row["id"]) if row.get("id") is not None else hashlib.sha256(_canonical(row["messages"]).encode()).hexdigest()[:16]


def content_key(row: Dict[str, Any]) -> str:
    """Digest of the non-assistant conversation text (prompt identity) used for split disjointness."""
    prompt = [(m["role"], " ".join(m["content"].split()).lower()) for m in row["messages"] if m["role"] != "assistant"]
    return hashlib.sha256(_canonical(prompt).encode()).hexdigest()


def dataset_sha256(rows: Sequence[Dict[str, Any]]) -> str:
    return hashlib.sha256("\n".join(_canonical(r) for r in rows).encode()).hexdigest()


# ------------------------------------------------------------------ assistant-only encoding
def _render(tok, messages, add_generation_prompt: bool, template_kwargs: Dict[str, Any]) -> str:
    return tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_generation_prompt,
                                   **template_kwargs)


def _ids(tok, text: str) -> List[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def encode_chat(tok, messages: Sequence[Dict[str, str]], max_len: Optional[int] = None,
                template_kwargs: Optional[Dict[str, Any]] = None, append_eos: bool = True) -> Tuple[List[int], List[int]]:
    """(input_ids, labels). Labels are -100 except the tokens of each assistant turn (its content plus whatever the
    template emits to close the turn, e.g. Qwen's <|im_end|>). If the conversation ends with an assistant turn and no
    EOS follows it, one EOS is appended and trained. Never truncates: raises SequenceTooLong."""
    tk = dict(template_kwargs or {})
    validate_row({"messages": list(messages)})
    full_text = _render(tok, messages, False, tk)
    ids = _ids(tok, full_text)
    labels = [IGNORE] * len(ids)
    last_start = last_end = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = _ids(tok, _render(tok, messages[:i], True, tk)) if i else []
        end = _ids(tok, _render(tok, messages[:i + 1], False, tk))
        if ids[:len(start)] != start or ids[:len(end)] != end or len(end) <= len(start):
            raise ChatTemplateMismatch(f"assistant turn {i}: incremental chat-template rendering is not a token prefix "
                                       "of the full conversation; refusing to guess the loss mask")
        labels[len(start):len(end)] = ids[len(start):len(end)]
        last_start, last_end = len(start), len(end)
    eos = getattr(tok, "eos_token_id", None)
    if append_eos and messages[-1]["role"] == "assistant" and eos is not None and eos not in ids[last_start:last_end]:
        ids.append(eos)
        labels.append(eos)
    if max_len is not None and len(ids) > max_len:
        raise SequenceTooLong(f"{len(ids)} tokens > max_len {max_len} (no truncation of labelled data)")
    if all(l == IGNORE for l in labels):
        raise ChatFormatError("encoded row has no trained token")
    return ids, labels


def to_row(ids: Sequence[int], labels: Sequence[int]) -> Tuple[List[int], List[float]]:
    """(ids, loss_mask) for efficiency.pack_rows: mask[t] = 1 when token t is a target (predicted from t-1)."""
    return list(ids), [0.0 if l == IGNORE else 1.0 for l in labels]


def token_stats(encoded: Iterable[Tuple[Sequence[int], Sequence[int]]]) -> Dict[str, int]:
    n = tot = trained = longest = 0
    for ids, labels in encoded:
        n += 1
        tot += len(ids)
        trained += sum(1 for l in labels if l != IGNORE)
        longest = max(longest, len(ids))
    return {"rows": n, "input_tokens": tot, "assistant_tokens": trained, "max_tokens": longest}


# ------------------------------------------------------------------ order and splits
def _key(seed: int, rid: str, salt: str = "") -> str:
    return hashlib.sha256(f"{seed}|{salt}|{rid}".encode()).hexdigest()


def deterministic_order(rows: Sequence[Dict[str, Any]], seed: int, salt: str = "order") -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda r: (_key(seed, row_id(r), salt), row_id(r)))


def stratified_subset(rows: Sequence[Dict[str, Any]], n: int, seed: int, family_key: str = "family",
                      salt: str = "subset") -> List[Dict[str, Any]]:
    """Deterministic family-balanced subset of n rows (round-robin over families, each family in seeded hash order).
    n <= 0 or n >= len(rows) returns every row (in seeded order)."""
    if n <= 0 or n >= len(rows):
        return deterministic_order(rows, seed, salt)
    fams: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        fams.setdefault(str(r.get(family_key, "_")), []).append(r)
    queues = [deterministic_order(v, seed, salt) for _, v in sorted(fams.items())]
    out: List[Dict[str, Any]] = []
    i = 0
    while len(out) < n:
        q = queues[i % len(queues)]
        if q:
            out.append(q.pop(0))
        i += 1
    return out


def make_splits(rows: Sequence[Dict[str, Any]], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 8401,
                family_key: str = "family") -> Dict[str, List[Dict[str, Any]]]:
    """Family-stratified, hash-assigned splits. Rows with an explicit 'split' keep it. Rows sharing a prompt identity
    (content_key) always land in the same split, so validation and test are content-disjoint from train."""
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum below 1")
    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(content_key(r), []).append(r)
    by_family: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {}
    for ck, members in groups.items():
        explicit = {m.get("split") for m in members if m.get("split")}
        if len(explicit) > 1:
            raise ValueError(f"rows with identical prompts carry different explicit splits {sorted(explicit)}")
        if explicit:
            name = explicit.pop()
            if name not in out:
                raise ValueError(f"unknown split {name!r}")
            out[name].extend(members)
            continue
        by_family.setdefault(str(members[0].get(family_key, "_")), []).append((ck, members))
    for _fam, items in sorted(by_family.items()):
        items.sort(key=lambda x: _key(seed, x[0], "split"))
        n = len(items)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        if n >= 3:
            n_test, n_val = max(1, n_test), max(1, n_val)
        for k, (_, members) in enumerate(items):
            name = "test" if k < n_test else "validation" if k < n_test + n_val else "train"
            out[name].extend(members)
    assert_disjoint(out)
    return {k: deterministic_order(v, seed, k) for k, v in out.items()}


def assert_disjoint(splits: Dict[str, Sequence[Dict[str, Any]]]) -> None:
    keys = {k: {content_key(r) for r in v} for k, v in splits.items()}
    names = sorted(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = keys[a] & keys[b]
            if both:
                raise ValueError(f"splits {a} and {b} share {len(both)} prompt(s)")


class SplitGuard:
    """Holds train / validation / test. Reading `.test` before `finalize_selection()` is recorded and makes the
    selection log report test_accessed=True; the flag is set by the guard itself, never by the caller."""

    def __init__(self, train: Sequence[dict], validation: Sequence[dict], test: Sequence[dict]):
        if not validation:
            raise ValueError("a validation split distinct from test is required for model selection")
        assert_disjoint({"train": train, "validation": validation, "test": test})
        self.train, self.validation = list(train), list(validation)
        self._test = list(test)
        self.test_sha256 = dataset_sha256(self._test)        # commitment computed at construction (not an evaluation)
        self.validation_sha256 = dataset_sha256(self.validation)
        self.train_sha256 = dataset_sha256(self.train)
        self.selection_final = False
        self.test_accessed_before_selection = False
        self.test_access_log: List[Dict[str, Any]] = []

    @property
    def test(self) -> List[dict]:
        if not self.selection_final:
            self.test_accessed_before_selection = True
        self.test_access_log.append({"ts": time.time(), "after_selection": self.selection_final})
        return list(self._test)

    def finalize_selection(self) -> None:
        self.selection_final = True

    def sizes(self) -> Dict[str, int]:
        return {"train": len(self.train), "validation": len(self.validation), "test": len(self._test)}


# ------------------------------------------------------------------ curriculum
def default_difficulty(row: Dict[str, Any]) -> float:
    """Explicit row['difficulty'] if present, else the assistant answer length in characters (a crude proxy)."""
    if isinstance(row.get("difficulty"), (int, float)):
        return float(row["difficulty"])
    return float(sum(len(m["content"]) for m in row["messages"] if m["role"] == "assistant"))


def curriculum_order(rows: Sequence[Dict[str, Any]], n_buckets: int = 3, replay_fraction: float = 0.25,
                     seed: int = 8401, family_key: str = "family",
                     difficulty: Callable[[Dict[str, Any]], float] = default_difficulty) -> List[Dict[str, Any]]:
    """Easy -> hard phases. Rows are ranked by difficulty (ties broken by the seeded hash) and cut into n_buckets equal
    buckets. Phase k emits bucket k interleaved round-robin across families (each family's rows in seeded order), and
    mixes in round(replay_fraction * |bucket k|) rows replayed from buckets < k (seeded, family-balanced). Every row
    of bucket k appears exactly once in phase k; replayed rows are repeats. Deterministic for a given seed."""
    if n_buckets < 1 or not 0 <= replay_fraction < 1:
        raise ValueError("n_buckets >= 1 and replay_fraction in [0, 1) required")
    ranked = sorted(rows, key=lambda r: (difficulty(r), _key(seed, row_id(r), "diff")))
    n = len(ranked)
    buckets = [ranked[(k * n) // n_buckets:((k + 1) * n) // n_buckets] for k in range(n_buckets)]

    def balanced(items: Sequence[dict], salt: str) -> List[dict]:
        fams: Dict[str, List[dict]] = {}
        for r in items:
            fams.setdefault(str(r.get(family_key, "_")), []).append(r)
        queues = [sorted(v, key=lambda r: _key(seed, row_id(r), salt)) for _, v in sorted(fams.items())]
        out, i = [], 0
        while any(queues):
            q = queues[i % len(queues)]
            if q:
                out.append(q.pop(0))
            i += 1
        return out

    order: List[Dict[str, Any]] = []
    for k, b in enumerate(buckets):
        phase = balanced(b, f"phase{k}")
        if k and replay_fraction:
            earlier = [r for bb in buckets[:k] for r in bb]
            replay = balanced(earlier, f"replay{k}")[:round(replay_fraction * len(b))]
            if replay:   # spread replayed rows evenly through the phase
                step = max(1, len(phase) // len(replay))
                merged: List[dict] = []
                ri = 0
                for j, r in enumerate(phase):
                    merged.append(r)
                    if (j + 1) % step == 0 and ri < len(replay):
                        merged.append(replay[ri])
                        ri += 1
                merged.extend(replay[ri:])
                phase = merged
        order.extend(phase)
    return order
