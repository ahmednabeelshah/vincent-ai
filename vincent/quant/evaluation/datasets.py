"""Leakage-resistant evaluation sets built from the quant task families.

Holdout axes (``HoldoutSpec``) - an item on any axis is EVAL-ONLY; ``HoldoutSpec.trainable`` is the matching training
filter (and ``contamination.holdout_violations`` refuses a training file that breaks it):

  family       whole families absent from training
  variant      family sub-variants absent from training (``meta.variant``)
  template     prompt templates absent from training (``meta.template``)
  param_range  generating-parameter ranges reserved for evaluation (``meta.params[name]`` inside ``[lo, hi]``)
  temporal     source-grounded items whose provenance snapshot date is AFTER the training cutoff. Grounded items dated
               on/before the cutoff could have been trained on and are DROPPED from eval sets.
  declared_param_band  non-train item whose generator declares split-disjoint parameter bands (``meta.band_params``)

Train-support probe (``probe_train_support``): the builder does not take the generator's word for its own split
discipline. It samples the ``train`` split of every family and records which families / variants / (variant, template)
pairs training can emit; eval items outside that empirical support get the ``family`` / ``variant`` / ``template``
axis, and the probe is stored in the manifest as evidence.

Items on no axis are recorded as stratum ``in_distribution`` (same-family fresh numbers, the V5/8B pilot design); the
runner reports them separately and ``require_holdout_axis`` drops them.

Two set kinds:
  frozen  canonical set from an explicit seed; written once (files chmod 0444), content-hashed; the ONLY kind the
          promotion gate accepts.
  fresh   randomized per run; the seed (drawn from ``secrets`` when not given) is recorded in the manifest so the set
          can be regenerated and audited. Used for perturbation / memorization checks.

``set_id`` = sha256 over (split, ordered item content hashes); ``items_sha256`` = sha256 of ``items.jsonl``. ``load``
recomputes both and every item hash; any edit is refused.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import secrets
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ...datafactory.corpus.guard import prompt_hash
from ...evalsuite.contamination import CANARY
from .protocol import EvalItem, FamilyLike, family_source_sha256, get_path, sha256_json, to_float

SCHEMA = "vincent.quant.evalset/v1"
KINDS = ("frozen", "fresh")
AXES = ("family", "variant", "template", "param_range", "temporal", "declared_param_band")


class EvalSetIntegrityError(RuntimeError):
    pass


def _date(v: Any) -> Optional[_dt.date]:
    if v in (None, ""):
        return None
    try:
        return _dt.date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


@dataclass
class HoldoutSpec:
    families: List[str] = field(default_factory=list)
    variants: Dict[str, List[str]] = field(default_factory=dict)          # family -> variants ("*" = any family)
    templates: List[str] = field(default_factory=list)                     # "tpl" or "family:tpl"
    param_ranges: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)  # family|"*" -> {param: [lo, hi]}
    training_cutoff: Optional[str] = None                                  # ISO date
    require_holdout_axis: bool = False
    variant_key: str = "variant"
    template_key: str = "template"
    params_key: str = "params"
    holdout_variant_flag: str = "holdout_variant"
    band_key: str = "band_params"
    date_keys: List[str] = field(default_factory=lambda: ["provenance.snapshot_date", "snapshot_date"])

    @classmethod
    def from_json(cls, d: Optional[Mapping[str, Any]]) -> "HoldoutSpec":
        return cls(**dict(d or {}))

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return sha256_json(self.to_json())

    # ------------------------------------------------------------------ classification
    def snapshot_date(self, meta: Mapping[str, Any]) -> Optional[_dt.date]:
        for k in self.date_keys:
            d = _date(get_path(meta or {}, k))
            if d:
                return d
        return None

    def axes_of(self, family: str, meta: Optional[Mapping[str, Any]], split: Optional[str] = None,
                probe: Optional[Mapping[str, Any]] = None) -> List[str]:
        meta = meta or {}
        out = []
        sup = (probe or {}).get(family)
        if family in self.families or (sup is not None and not sup.get("n")):
            out.append("family")
        var = meta.get(self.variant_key)
        if (var is not None and (str(var) in self.variants.get(family, []) or str(var) in self.variants.get("*", []))) \
                or meta.get(self.holdout_variant_flag) is True \
                or (sup and sup.get("n") and var is not None and str(var) not in sup.get("variants", [])):
            out.append("variant")
        tpl = meta.get(self.template_key)
        if tpl is not None and (str(tpl) in self.templates or f"{family}:{tpl}" in self.templates
                                or (sup and sup.get("n") and template_key(var, tpl) not in sup.get("templates", []))):
            out.append("template")
        params = meta.get(self.params_key) or {}
        if isinstance(params, Mapping):
            for scope in (family, "*"):
                for name, (lo, hi) in (self.param_ranges.get(scope) or {}).items():
                    v = to_float(params.get(name))
                    if v is not None and lo <= v <= hi:
                        out.append("param_range")
                        break
                if "param_range" in out:
                    break
        cutoff, d = _date(self.training_cutoff), self.snapshot_date(meta)
        if cutoff and d and d > cutoff:
            out.append("temporal")
        if split not in (None, "train") and meta.get(self.band_key):
            out.append("declared_param_band")
        return out

    def pre_cutoff_grounded(self, meta: Optional[Mapping[str, Any]]) -> bool:
        cutoff, d = _date(self.training_cutoff), self.snapshot_date(meta or {})
        return bool(cutoff and d and d <= cutoff)

    def trainable(self, family: str, meta: Optional[Mapping[str, Any]]) -> bool:
        """Training-side filter: False for anything on a configured holdout axis."""
        return not self.axes_of(family, meta)


def template_key(variant: Any, template: Any) -> str:
    return f"{variant}::{template}"


def probe_train_support(families: Mapping[str, FamilyLike], n_per_family: int = 300, seed: int = 0,
                        split: str = "train") -> Dict[str, Dict[str, Any]]:
    """Empirical training support: what ``generate(rng, "train")`` emits per family (variants, variant::template).
    A family whose train generation fails or yields nothing has ``n == 0`` (entirely held out)."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(families):
        rng = random.Random(f"probe|{seed}|{split}|{name}")
        variants, templates, n, err = set(), set(), 0, None
        for _ in range(n_per_family):
            try:
                it = families[name].generate(rng, split)
            except Exception as e:                                    # e.g. every variant held out of train
                err = f"{type(e).__name__}: {str(e)[:120]}"
                break
            meta = dict(getattr(it, "meta", {}) or {})
            v, t = meta.get("variant"), meta.get("template")
            variants.add(str(v))
            templates.add(template_key(v, t))
            n += 1
        out[name] = {"n": n, "variants": sorted(variants), "templates": sorted(templates), "error": err,
                     "split": split, "seed": seed}
    return out


@dataclass
class EvalSet:
    manifest: Dict[str, Any]
    records: List[Dict[str, Any]]          # {"item": EvalItem json, "sha256": content hash, "axes": [...]}

    @property
    def set_id(self) -> str:
        return self.manifest["set_id"]

    def items(self) -> List[EvalItem]:
        return [EvalItem(**r["item"]) for r in self.records]

    def axes(self) -> Dict[str, List[str]]:
        return {r["item"]["id"]: r["axes"] for r in self.records}

    def item_hashes(self) -> List[str]:
        return [r["sha256"] for r in self.records]

    def prompt_hashes(self) -> List[str]:
        return [prompt_hash(r["item"]["prompt"]) for r in self.records]


def compute_set_id(split: str, item_hashes: Sequence[str]) -> str:
    return sha256_json({"schema": SCHEMA, "split": split, "items": list(item_hashes)})


def build_eval_set(families: Mapping[str, FamilyLike], spec: HoldoutSpec, *, kind: str = "frozen", split: str = "test",
                   seed: Optional[int] = None, n_per_family: int = 16, only: Optional[Iterable[str]] = None,
                   attempts_per_item: int = 50, probe: Optional[Mapping[str, Any]] = None) -> EvalSet:
    """``probe``: ``probe_train_support(...)`` output; items outside the empirical train support get holdout axes."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if seed is None:
        if kind == "frozen":
            raise ValueError("a frozen canonical set needs an explicit seed")
        seed = secrets.randbits(63)
    names = sorted(only) if only else sorted(families)
    missing = [n for n in names if n not in families]
    if missing:
        raise KeyError(f"unknown families {missing}")
    records: List[Dict[str, Any]] = []
    seen_prompts, seen_ids = set(), set()
    dropped: Counter = Counter()
    attempts: Dict[str, int] = {}
    for name in names:
        fam = families[name]
        rng = random.Random(f"{seed}|{split}|{name}")
        got = tries = 0
        while got < n_per_family and tries < n_per_family * attempts_per_item:
            tries += 1
            it = EvalItem.from_item(fam.generate(rng, split))
            if spec.pre_cutoff_grounded(it.meta):
                dropped["pre_cutoff_grounded"] += 1
                continue
            ph = prompt_hash(it.prompt)
            if ph in seen_prompts:
                dropped["duplicate_prompt"] += 1
                continue
            axes = spec.axes_of(it.family, it.meta, split, probe)
            if spec.require_holdout_axis and not axes:
                dropped["not_held_out"] += 1
                continue
            base, k = it.id, 1
            while it.id in seen_ids:
                k += 1
                it.id = f"{base}#{k}"
            seen_prompts.add(ph)
            seen_ids.add(it.id)
            records.append({"item": it.to_json(), "sha256": it.content_sha256(), "axes": axes})
            got += 1
        attempts[name] = tries
        if got < n_per_family:
            dropped[f"short:{name}"] += n_per_family - got
    hashes = [r["sha256"] for r in records]
    per_family = Counter(r["item"]["family"] for r in records)
    per_axis = Counter(a for r in records for a in (r["axes"] or ["in_distribution"]))
    man = {"schema": SCHEMA, "kind": kind, "split": split, "seed": seed, "n_per_family": n_per_family,
           "n_items": len(records), "set_id": compute_set_id(split, hashes), "items_sha256": None,
           "families": dict(sorted(per_family.items())), "axes": dict(sorted(per_axis.items())),
           "holdout_spec": spec.to_json(), "holdout_spec_sha256": spec.digest(),
           "family_sources": {n: family_source_sha256(families[n]) for n in names},
           "dropped": dict(sorted(dropped.items())), "attempts": attempts, "created": time.time(), "canary": CANARY,
           "train_probe": dict(probe) if probe else None}
    man["items_sha256"] = hashlib.sha256(_items_bytes(records)).hexdigest()
    return EvalSet(man, records)


def _items_bytes(records: Sequence[Dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records).encode()


def write_eval_set(es: EvalSet, out_dir: Path) -> Path:
    """Write once. Re-writing the identical set is a no-op; a different set into the same directory is refused."""
    out = Path(out_dir)
    mpath = out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old.get("set_id") == es.set_id and old.get("items_sha256") == es.manifest["items_sha256"]:
            return out
        raise EvalSetIntegrityError(f"{out} already holds eval set {old.get('set_id')}; eval sets are immutable")
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_bytes(_items_bytes(es.records))
    mpath.write_text(json.dumps(es.manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for p in (out / "items.jsonl", mpath):
        os.chmod(p, 0o444)
    return out


def load_eval_set(path: Path) -> EvalSet:
    p = Path(path)
    man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != SCHEMA:
        raise EvalSetIntegrityError(f"{p}: unknown eval-set schema {man.get('schema')!r}")
    raw = (p / "items.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != man.get("items_sha256"):
        raise EvalSetIntegrityError(f"{p}/items.jsonl does not match its manifest digest (edited?)")
    records = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    for r in records:
        if EvalItem(**r["item"]).content_sha256() != r["sha256"]:
            raise EvalSetIntegrityError(f"{p}: item {r['item'].get('id')} content hash mismatch")
    if compute_set_id(man["split"], [r["sha256"] for r in records]) != man.get("set_id"):
        raise EvalSetIntegrityError(f"{p}: set_id does not match its items")
    if len(records) != man.get("n_items"):
        raise EvalSetIntegrityError(f"{p}: item count mismatch")
    return EvalSet(man, records)
