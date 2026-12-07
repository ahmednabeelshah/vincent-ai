"""Sharded, resumable, multi-process data factory.

Stages per record (map side, one worker per shard):
  generate -> provenance -> license gate -> independent verification -> in-shard exact dedupe -> contamination
  -> (after the shard) MinHash signatures + band keys
Reduce side (:func:`merge`): global exact dedupe (content hash) -> LSH near-dedupe across shards (sort by band key,
confirm by signature agreement, union-find, keep earliest) -> content-addressed output shards + manifest.

Determinism: record i (global index) belongs to shard ``i * n_shards // n_records`` (contiguous ranges), uses generator
``gens[i % len(gens)]`` and the seed string ``f"{seed}:{generator}:{i}"``. The output therefore does not depend on the
number of workers, on scheduling order, or on interruptions (tested).
Resume: each shard writes ``work/<shard>.partial.jsonl`` plus a checkpoint ``{n_done, n_lines, stats}`` every
``checkpoint_every`` inputs; on restart the partial file is truncated to ``n_lines`` and processing restarts at
``n_done``. A finished shard writes ``<shard>.done.json`` atomically (rename) after its signatures, and is skipped.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..generators import GENERATORS
from ..generators.checks import verify_batch
from .contamination import BenchmarkIndex
from .lsh import MinHashLSH, global_dedupe
from .manifest import SCHEMA_VERSION, Manifest, dataset_hash, sha256_file
from .provenance import add_transform, content_hash, new_provenance
from .sources import SourceRegistry

STAGE_VERSION = "1.0.0"


@dataclass
class FactoryConfig:
    name: str
    out_dir: str
    n_records: int
    n_shards: int = 8
    workers: int = 2
    seed: int = 0
    generators: Optional[List[str]] = None
    checkpoint_every: int = 500
    near_dup_threshold: float = 0.8
    num_perm: int = 128
    bands: int = 32
    benchmarks: List[Dict[str, Any]] = field(default_factory=list)   # [{"path","name","text_keys"}]
    sources: Optional[Dict[str, dict]] = None
    out_records_per_shard: int = 5000
    version: str = "1.0.0"
    parent: Optional[str] = None
    stop_after: Optional[int] = None     # testing hook: stop each shard after this many inputs (simulated crash)

    def gen_names(self) -> List[str]:
        return list(self.generators or sorted(GENERATORS))

    def public(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("out_dir", "workers", "stop_after", "version", "parent"):
            d.pop(k)
        return d


def shard_range(shard: int, n_records: int, n_shards: int) -> Tuple[int, int]:
    return shard * n_records // n_shards, (shard + 1) * n_records // n_shards


def shard_of(i: int, n_records: int, n_shards: int) -> int:
    s = i * n_shards // n_records
    while shard_range(s, n_records, n_shards)[0] > i:
        s -= 1
    while shard_range(s, n_records, n_shards)[1] <= i:
        s += 1
    return s


def make_record(i: int, cfg: FactoryConfig, gens: Sequence[str], licenses: SourceRegistry) -> Dict[str, Any]:
    gname = gens[i % len(gens)]
    g = GENERATORS[gname]
    seed = f"{cfg.seed}:{gname}:{i}"
    level = 1 + (i // len(gens)) % 3
    d = g(random.Random(seed), level)
    rec = {"id": f"{cfg.name}-{i:09d}", "domain": g.domain, "task": d["task"], "lang": d.get("lang", "en"),
           "prompt": d["prompt"], "response": d["response"], "verifier": g.check, "spec": d["spec"],
           "meta": {"template": d["template"], "difficulty": d.get("difficulty", level)},
           "provenance": new_provenance(g.name, g.version, seed, g.source, licenses.license_of(g.source) or "UNKNOWN")}
    return rec


BOILERPLATE_PREFIXES = ("TOOLS: ", "SCHEMA: ")


def dedupe_text(rec: Dict[str, Any]) -> str:
    """Text used for near-dup detection: prompt + response minus shared boilerplate lines (tool / schema catalogs),
    which otherwise dominate the shingle set and make every record of a family look like a near-duplicate."""
    lines = [l for l in rec["prompt"].splitlines() if not l.startswith(BOILERPLATE_PREFIXES)]
    return "\n".join(lines) + "\n" + rec["response"]


def _bench_index(cfg: FactoryConfig) -> Optional[BenchmarkIndex]:
    if not cfg.benchmarks:
        return None
    idx = BenchmarkIndex()
    for b in cfg.benchmarks:
        idx.add_jsonl(Path(b["path"]), b.get("name"), b.get("text_keys", ("question",)))
    return idx


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def process_shard(args: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Map side for one shard. Returns its stats (also persisted in the done marker)."""
    shard, cfgd = args
    cfg = FactoryConfig(**cfgd)
    work = Path(cfg.out_dir) / "work"
    work.mkdir(parents=True, exist_ok=True)
    tag = f"shard-{shard:05d}"
    done, ckpt, part = work / f"{tag}.done.json", work / f"{tag}.ckpt.json", work / f"{tag}.partial.jsonl"
    if done.exists():
        return json.loads(done.read_text())
    gens = cfg.gen_names()
    licenses = SourceRegistry(cfg.sources)
    bench = _bench_index(cfg)
    lo, hi = shard_range(shard, cfg.n_records, cfg.n_shards)
    stats: Counter = Counter()
    timing: Dict[str, float] = defaultdict(float)
    n_done, n_lines = lo, 0
    seen: set = set()
    if ckpt.exists():
        ck = json.loads(ckpt.read_text())
        n_done, n_lines, stats, timing = ck["n_done"], ck["n_lines"], Counter(ck["stats"]), defaultdict(float, ck["timing"])
        lines = part.read_text(encoding="utf-8").splitlines()[:n_lines] if part.exists() else []
        part.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
        seen = {json.loads(l)["provenance"]["content_hash"] for l in lines}
    elif part.exists():
        part.unlink()
    processed = 0
    with open(part, "a", encoding="utf-8") as sink:
        while n_done < hi:
            if cfg.stop_after is not None and processed >= cfg.stop_after:
                return {"interrupted": True, "shard": shard}
            j = min(hi, n_done + cfg.checkpoint_every)
            t = time.perf_counter()
            recs = [make_record(i, cfg, gens, licenses) for i in range(n_done, j)]
            timing["generate"] += time.perf_counter() - t
            stats["generated"] += len(recs)
            t = time.perf_counter()
            ok_lic = []
            for r in recs:
                p = r["provenance"]
                dec = licenses.check(p["source"], p["source_license"], p.get("teacher"))
                if dec.allowed:
                    add_transform(r, "license", STAGE_VERSION)
                    ok_lic.append(r)
                else:
                    stats["rej_license"] += 1
            timing["license"] += time.perf_counter() - t
            t = time.perf_counter()
            verdicts = verify_batch(ok_lic)
            timing["verify"] += time.perf_counter() - t
            t2 = 0.0
            for r, v in zip(ok_lic, verdicts):
                p = r["provenance"]
                p.update(verifier=v.check, verifier_version=v.version, verdict=v.ok, verdict_detail=v.detail[:200])
                add_transform(r, "verify", v.version)
                if not v.ok:
                    stats["rej_unverified"] += 1
                    stats[f"rej_unverified:{r['domain']}"] += 1
                    continue
                t = time.perf_counter()
                h = content_hash(r)
                p["content_hash"] = h
                if h in seen:
                    stats["rej_duplicate_exact"] += 1
                    t2 += time.perf_counter() - t
                    continue
                seen.add(h)
                add_transform(r, "dedupe_exact", STAGE_VERSION)
                t2 += time.perf_counter() - t
                t = time.perf_counter()
                hit = bench.check(r["prompt"] + "\n" + r["response"]) if bench else None
                timing["decontam"] += time.perf_counter() - t
                if hit:
                    stats["rej_contaminated"] += 1
                    stats[f"rej_contaminated:{hit.method}"] += 1
                    continue
                add_transform(r, "decontam", BenchmarkIndex.VERSION)
                sink.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_lines += 1
                stats["kept"] += 1
                stats[f"kept:{r['domain']}"] += 1
            timing["dedupe_exact"] += t2
            processed += j - n_done
            n_done = j
            sink.flush()
            _atomic_write(ckpt, json.dumps({"n_done": n_done, "n_lines": n_lines, "stats": dict(stats), "timing": dict(timing)}))
    t = time.perf_counter()
    lsh = MinHashLSH(cfg.num_perm, cfg.bands)
    texts = [dedupe_text(json.loads(l)) for l in part.read_text(encoding="utf-8").splitlines()]
    sigs = np.stack([lsh.signature(x) for x in texts]) if texts else np.zeros((0, cfg.num_perm), dtype=np.uint64)
    np.save(work / f"{tag}.sig.npy", sigs)
    timing["minhash"] += time.perf_counter() - t
    out = {"shard": shard, "stats": dict(stats), "timing": dict(timing), "n_lines": n_lines}
    _atomic_write(done, json.dumps(out))
    return out


def run_shards(cfg: FactoryConfig) -> List[Dict[str, Any]]:
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(s, asdict(cfg)) for s in range(cfg.n_shards)]
    if cfg.workers <= 1:
        return [process_shard(j) for j in jobs]
    with get_context("fork").Pool(cfg.workers, initializer=_init_worker) as pool:
        return list(pool.imap(process_shard, jobs))


def _init_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        os.nice(5)
    except OSError:
        pass


def merge(cfg: FactoryConfig) -> Tuple[Manifest, Dict[str, Any]]:
    """Reduce side: global exact + near dedupe, content-addressed shards, manifest."""
    out, work = Path(cfg.out_dir), Path(cfg.out_dir) / "work"
    t0 = time.perf_counter()
    recs: List[Dict[str, Any]] = []
    sigs = []
    for s in range(cfg.n_shards):
        tag = f"shard-{s:05d}"
        if not (work / f"{tag}.done.json").exists():
            raise RuntimeError(f"{tag} not finished; rerun run_shards")
        recs += [json.loads(l) for l in (work / f"{tag}.partial.jsonl").read_text(encoding="utf-8").splitlines()]
        sigs.append(np.load(work / f"{tag}.sig.npy"))
    sig = np.concatenate(sigs) if sigs else np.zeros((0, cfg.num_perm), dtype=np.uint64)
    t_load = time.perf_counter() - t0
    t = time.perf_counter()
    seen, keep_exact = set(), np.zeros(len(recs), dtype=bool)
    for k, r in enumerate(recs):
        h = r["provenance"]["content_hash"]
        if h not in seen:
            seen.add(h)
            keep_exact[k] = True
    recs = [r for r, k in zip(recs, keep_exact) if k]
    sig = sig[keep_exact]
    lsh = MinHashLSH(cfg.num_perm, cfg.bands)
    keep, dstats = global_dedupe(sig, lsh.band_keys(sig), cfg.near_dup_threshold)
    t_dedupe = time.perf_counter() - t
    t = time.perf_counter()
    final = []
    for r, k in zip(recs, keep):
        if k:
            add_transform(r, "dedupe_near", STAGE_VERSION)
            final.append(r)
    for old in out.glob("shard-*.jsonl"):
        old.unlink()
    shards = []
    for a in range(0, len(final), cfg.out_records_per_shard):
        chunk = final[a:a + cfg.out_records_per_shard]
        tmp = out / "shard.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chunk), encoding="utf-8")
        h = sha256_file(tmp)
        name = f"shard-{h[:16]}.jsonl"
        os.replace(tmp, out / name)
        shards.append({"file": name, "sha256": h, "records": len(chunk), "bytes": (out / name).stat().st_size})
    (out / "records.idx").write_text("\n".join(sorted(r["provenance"]["content_hash"] for r in final)) + "\n")
    t_write = time.perf_counter() - t
    by_dom = Counter(r["domain"] for r in final)
    stats = {"final_records": len(final), "removed_exact_cross_shard": int((~keep_exact).sum()),
             "removed_near_dup": dstats["removed"], "lsh_candidates": dstats["candidates"], "per_domain": dict(by_dom)}
    m = Manifest(name=cfg.name, version=cfg.version, schema_version=SCHEMA_VERSION, config=cfg.public(), shards=shards,
                 stats=stats, dataset_hash=dataset_hash([s["sha256"] for s in shards]), parent=cfg.parent)
    m.save(out / "manifest.json")
    return m, {"load_s": t_load, "dedupe_s": t_dedupe, "write_s": t_write, "n_in": len(keep_exact)}


def build(cfg: FactoryConfig) -> Tuple[Manifest, Dict[str, Any]]:
    t = time.perf_counter()
    shard_stats = run_shards(cfg)
    t_map = time.perf_counter() - t
    m, mt = merge(cfg)
    agg: Counter = Counter()
    timing: Dict[str, float] = defaultdict(float)
    for s in shard_stats:
        agg.update(s["stats"])
        for k, v in s["timing"].items():
            timing[k] += v
    return m, {"map_wall_s": t_map, "merge": mt, "stats": dict(agg), "stage_cpu_s": dict(timing)}
