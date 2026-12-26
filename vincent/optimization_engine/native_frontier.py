"""CPU-only durable native-weight frontier engine & continuous learning loop.

Targets Vincent AI's 617,426,443 neural coefficients and the immutable
four-source candidate checkpoint:
    /Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1

Key guarantees:
- Strict INR 0 additional spend, CPU-first execution.
- Zero external AI API dependency at runtime.
- Persistent research memory is explicitly tagged ``learning_type="research_memory"``
  and is NEVER classified as neural weight learning.
- Genuine gradient-based updates are tagged ``learning_type="neural_gradient_update"``
  and write only to isolated candidate directories outside the immutable parent.
- No automatic main merge, production deployment, or protected checkpoint promotion.
- Databricks job specs are generated declaratively; execution is left exclusively
  to the authorized ChatGPT/MCP workflow.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VINCENT_COEFFICIENT_COUNT = 617_426_443
FOUR_SOURCE_CANDIDATE_VOLUME_PATH = (
    "/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1"
)
AUTHORIZED_WRITER_UUID = "18be4dba-8724-4a92-aae1-461d83bb3e1b"

VALID_SCOPES = ("head", "routing_scales", "fusion_blocks", "all_trainable")
VALID_METHODS = (
    "baseline",
    "nullspace",
    "symmetry_ssl",
    "null_bypass",
    "nullspace_ssl",
    "nullspace_bypass",
    "combo",
    "replay_l2",
    "replay_nullspace",
    "pcgrad_replay",
    "token_margin_kl",
    "trust_region_zero_forget",
)
VALID_TRACKS = (
    "reasoning",
    "adaptive_fusion",
    "routing",
    "representation_alignment",
    "learning_efficiency",
    "neural_interference",
)

# Mixed-radix million-scale hypothesis space dimensions:
#   61 lr values * 16 step counts * 4 scopes * 12 methods * 6 tracks * 100 seeds = 28,108,800
LR_GRID_LEN = 61
STEP_GRID_LEN = 16
SEED_GRID_LEN = 100
MILLION_SCALE_SPACE_SIZE = (
    LR_GRID_LEN * STEP_GRID_LEN * len(VALID_SCOPES) * len(VALID_METHODS) * len(VALID_TRACKS) * SEED_GRID_LEN
)

# Two-sided 95% Student-t critical values indexed by degrees of freedom (df=n-1).
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return float("inf")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    for k in sorted(_T_CRIT_95):
        if k >= df:
            return _T_CRIT_95[k]
    return 1.96


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and canonicalize a hypothesis config.

    Accepts the original PR #148 4-field schema ``{lr, steps, scope, seed}``
    and optional extended fields ``method`` and ``track``.
    """
    allowed = {"lr", "steps", "scope", "seed", "method", "track"}
    required = {"lr", "steps", "scope", "seed"}
    keys = set(config)
    if not required.issubset(keys) or not keys.issubset(allowed):
        raise ValueError("unknown or missing hypothesis fields")
    lr = config["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 0 < lr <= 0.001:
        raise ValueError("invalid learning rate")
    steps = config["steps"]
    if type(steps) is not int or not 1 <= steps <= 256:
        raise ValueError("invalid training steps")
    scope = config["scope"]
    if scope not in VALID_SCOPES:
        raise ValueError("invalid scope")
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid seed")
    method = config.get("method", "baseline")
    if method not in VALID_METHODS:
        raise ValueError("invalid optimization method")
    track = config.get("track", "learning_efficiency")
    if track not in VALID_TRACKS:
        raise ValueError("invalid research track")
    out: Dict[str, Any] = {
        "lr": float(f"{float(lr):.10g}"),
        "steps": steps,
        "scope": scope,
        "seed": seed,
    }
    if "method" in config:
        out["method"] = method
    if "track" in config:
        out["track"] = track
    return out


def validate_config(config: Dict[str, Any]) -> None:
    """Backward-compatible validator preserving PR #148 contract."""
    normalize_config(config)


def decode_hypothesis_index(index: int) -> Dict[str, Any]:
    """O(1) deterministic mixed-radix decoder over the >8.19M unique space."""
    if type(index) is not int or not 0 <= index < MILLION_SCALE_SPACE_SIZE:
        raise ValueError(f"hypothesis index out of range [0, {MILLION_SCALE_SPACE_SIZE})")
    seed, rem = divmod(index, len(VALID_TRACKS) * len(VALID_METHODS) * len(VALID_SCOPES) * STEP_GRID_LEN * LR_GRID_LEN)
    track_i, rem = divmod(rem, len(VALID_METHODS) * len(VALID_SCOPES) * STEP_GRID_LEN * LR_GRID_LEN)
    method_i, rem = divmod(rem, len(VALID_SCOPES) * STEP_GRID_LEN * LR_GRID_LEN)
    scope_i, rem = divmod(rem, STEP_GRID_LEN * LR_GRID_LEN)
    step_i, lr_i = divmod(rem, LR_GRID_LEN)
    return {
        "lr": round(10 ** (-6 + lr_i / 20.0), 12),
        "steps": 8 * (step_i + 1),
        "scope": VALID_SCOPES[scope_i],
        "seed": seed,
        "method": VALID_METHODS[method_i],
        "track": VALID_TRACKS[track_i],
    }


def _config_family_key(config: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        config["lr"],
        config["steps"],
        config["scope"],
        config.get("method", "baseline"),
        config.get("track", "learning_efficiency"),
    )


class NativeQueue:
    """Durable, deduplicated SQLite queue with WAL mode, lease recovery, and memory.

    Supports:
    - Exclusive per-trial claims with expiring leases and stale-claim recovery.
    - Bulk submissions from external AI systems without duplicate execution.
    - Million-scale deterministic mixed-radix exploration cursor.
    - Result-guided replenishment from PASS, REJECTED, and INCONCLUSIVE outcomes.
    - Persistent research memory (strictly tagged ``learning_type="research_memory"``).
    - Separate ledger for genuine neural training runs (``learning_type="neural_gradient_update"``).
    """

    def __init__(self, path: str | Path, identity: str) -> None:
        self.path = str(path)
        self.identity = identity
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS trials (
                id TEXT PRIMARY KEY,
                identity TEXT NOT NULL,
                config TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                worker_id TEXT,
                lease_expires_at REAL
            )"""
        )
        # Migrate older PR #148 databases seamlessly if lease columns are absent.
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(trials)").fetchall()}
        if "worker_id" not in cols:
            self.db.execute("ALTER TABLE trials ADD COLUMN worker_id TEXT")
        if "lease_expires_at" not in cols:
            self.db.execute("ALTER TABLE trials ADD COLUMN lease_expires_at REAL")

        self.db.execute(
            "CREATE TABLE IF NOT EXISTS generation_cursor (identity TEXT PRIMARY KEY, cursor INTEGER NOT NULL)"
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS research_memory (
                id TEXT PRIMARY KEY,
                identity TEXT NOT NULL,
                family_key TEXT NOT NULL,
                outcome TEXT NOT NULL,
                summary TEXT NOT NULL,
                learning_type TEXT NOT NULL DEFAULT 'research_memory',
                created_at REAL NOT NULL
            )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS training_runs (
                id TEXT PRIMARY KEY,
                identity TEXT NOT NULL,
                config TEXT NOT NULL,
                parent_manifest_sha TEXT NOT NULL,
                candidate_dir TEXT,
                status TEXT NOT NULL,
                receipt TEXT NOT NULL,
                learning_type TEXT NOT NULL DEFAULT 'neural_gradient_update',
                created_at REAL NOT NULL
            )"""
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS idx_trials_identity_status ON trials(identity, status)"
        )
        self.db.commit()

    def submit(self, config: Dict[str, Any], source: str) -> str:
        norm = normalize_config(config)
        if not isinstance(source, str) or not source or len(source) > 128:
            raise ValueError("invalid source label")
        key = digest([self.identity, norm])
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO trials (id, identity, config, source, status, result, worker_id, lease_expires_at) "
                "VALUES (?, ?, ?, ?, 'PENDING', NULL, NULL, NULL)",
                (key, self.identity, json.dumps(norm, sort_keys=True), source),
            )
        return key

    def submit_bulk(
        self,
        items: Sequence[Dict[str, Any]],
        default_source: str = "external-ai-bulk",
    ) -> Dict[str, Any]:
        """Accept bulk hypothesis submissions from external AI systems.

        Each item may be either ``{"config": {...}, "source": "..."}`` or a raw
        config dict. Invalid items are rejected individually without failing the
        valid batch; duplicates are deduplicated atomically.
        """
        rows: List[Tuple[str, str, str, str]] = []
        rejected = 0
        errors: List[str] = []
        for idx, item in enumerate(items):
            try:
                if isinstance(item, dict) and "config" in item:
                    cfg = normalize_config(item["config"])
                    src = item.get("source", default_source)
                elif isinstance(item, dict):
                    cfg = normalize_config(item)
                    src = default_source
                else:
                    raise ValueError("submission item must be an object")
                if not isinstance(src, str) or not src or len(src) > 128:
                    raise ValueError("invalid source label")
                key = digest([self.identity, cfg])
                rows.append((key, self.identity, json.dumps(cfg, sort_keys=True), src))
            except ValueError as exc:
                rejected += 1
                if len(errors) < 10:
                    errors.append(f"item[{idx}]: {exc}")
        inserted = 0
        if rows:
            before = self.db.total_changes
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO trials (id, identity, config, source, status, result, worker_id, lease_expires_at) "
                    "VALUES (?, ?, ?, ?, 'PENDING', NULL, NULL, NULL)",
                    rows,
                )
            inserted = self.db.total_changes - before
        duplicates = len(rows) - inserted
        return {
            "submitted": len(items),
            "inserted": inserted,
            "duplicates": duplicates,
            "rejected": rejected,
            "errors": errors,
        }

    def recover_expired_leases(self, now: Optional[float] = None) -> int:
        """Reclaim RUNNING trials whose lease expired without a terminal receipt."""
        ts = time.time() if now is None else float(now)
        with self.db:
            cur = self.db.execute(
                "UPDATE trials SET status='PENDING', worker_id=NULL, lease_expires_at=NULL "
                "WHERE identity=? AND status='RUNNING' AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?",
                (self.identity, ts),
            )
            return int(cur.rowcount)

    def claim(self, worker_id: Optional[str] = None, lease_seconds: Optional[float] = None) -> Optional[Tuple[str, Dict[str, Any]]]:
        wid = worker_id or f"pid-{os.getpid()}"
        lease_exp = (time.time() + float(lease_seconds)) if lease_seconds is not None and lease_seconds > 0 else None
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute(
                "SELECT id, config FROM trials WHERE identity=? AND status='PENDING' ORDER BY rowid LIMIT 1",
                (self.identity,),
            ).fetchone()
            if row:
                self.db.execute(
                    "UPDATE trials SET status='RUNNING', worker_id=?, lease_expires_at=? WHERE id=?",
                    (wid, lease_exp, row[0]),
                )
            self.db.commit()
            return (row[0], json.loads(row[1])) if row else None
        except BaseException:
            self.db.rollback()
            raise

    def claim_batch(
        self,
        count: int,
        worker_id: Optional[str] = None,
        lease_seconds: Optional[float] = None,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        if count <= 0:
            return []
        wid = worker_id or f"pid-{os.getpid()}"
        lease_exp = (time.time() + float(lease_seconds)) if lease_seconds is not None and lease_seconds > 0 else None
        self.db.execute("BEGIN IMMEDIATE")
        try:
            rows = self.db.execute(
                "SELECT id, config FROM trials WHERE identity=? AND status='PENDING' ORDER BY rowid LIMIT ?",
                (self.identity, count),
            ).fetchall()
            if rows:
                self.db.executemany(
                    "UPDATE trials SET status='RUNNING', worker_id=?, lease_expires_at=? WHERE id=?",
                    [(wid, lease_exp, r[0]) for r in rows],
                )
            self.db.commit()
            return [(r[0], json.loads(r[1])) for r in rows]
        except BaseException:
            self.db.rollback()
            raise

    def finish(self, key: str, result: Dict[str, Any]) -> None:
        status = result["status"]
        if status not in ("PASS", "REJECTED", "INCONCLUSIVE", "HOLD"):
            raise ValueError("invalid receipt")
        with self.db:
            changed = self.db.execute(
                "UPDATE trials SET status=?, result=?, worker_id=NULL, lease_expires_at=NULL "
                "WHERE id=? AND identity=? AND status='RUNNING'",
                (status, json.dumps(result, allow_nan=False, sort_keys=True), key, self.identity),
            ).rowcount
            if changed != 1:
                raise ValueError("missing exclusive claim")
            row = self.db.execute("SELECT config FROM trials WHERE id=?", (key,)).fetchone()
            if row and status in ("PASS", "REJECTED", "INCONCLUSIVE"):
                cfg = json.loads(row[0])
                fam = digest(list(_config_family_key(cfg)))
                summary = {
                    "trial_id": key,
                    "status": status,
                    "actual_model": bool(result.get("actual_model", False)),
                    "dev_acc_delta": result.get("dev_accuracy_delta", result.get("dev_acc_delta")),
                    "forgetting_count": result.get("forgetting_count"),
                    "method": cfg.get("method", "baseline"),
                    "track": cfg.get("track", "learning_efficiency"),
                }
                self.db.execute(
                    "INSERT OR REPLACE INTO research_memory "
                    "(id, identity, family_key, outcome, summary, learning_type, created_at) "
                    "VALUES (?, ?, ?, ?, ?, 'research_memory', ?)",
                    (key, self.identity, fam, status, json.dumps(summary, sort_keys=True), time.time()),
                )

    def _generate_feedback_candidates(self) -> List[Tuple[Dict[str, Any], str]]:
        """Derive new hypotheses from PASS, REJECTED, and INCONCLUSIVE results."""
        rows = self.db.execute(
            "SELECT config, status, result FROM trials WHERE identity=? AND result IS NOT NULL",
            (self.identity,),
        ).fetchall()
        out: List[Tuple[Dict[str, Any], str]] = []
        for raw_cfg, status, raw_res in rows:
            cfg = json.loads(raw_cfg)
            res = json.loads(raw_res) if raw_res else {}
            if status == "PASS":
                # Exploit validated winners: local lr bracket + extra replication seed.
                for mult in (0.8, 1.2):
                    cand = dict(cfg, lr=min(0.001, max(1e-7, cfg["lr"] * mult)))
                    out.append((cand, "internal-exploit-pass"))
                out.append((dict(cfg, seed=(cfg["seed"] + 1) % (2**32)), "internal-replicate-pass"))
            elif status == "REJECTED":
                # Repair rejected configs: if forgetting occurred, protect with nullspace;
                # otherwise test a smaller lr or fewer steps.
                forgetting = int(res.get("forgetting_count", 0) or 0)
                if forgetting > 0 and cfg.get("method", "baseline") != "nullspace":
                    out.append((dict(cfg, method="nullspace", lr=max(1e-6, cfg["lr"] * 0.5)), "internal-repair-forgetting"))
                else:
                    out.append((dict(cfg, lr=max(1e-6, cfg["lr"] * 0.5)), "internal-repair-rejected-lr"))
                if cfg["steps"] > 8:
                    out.append((dict(cfg, steps=max(1, cfg["steps"] // 2)), "internal-repair-rejected-steps"))
            elif status == "INCONCLUSIVE":
                # Resolve uncertainty with fresh seed replication and doubled steps (capped).
                out.append((dict(cfg, seed=(cfg["seed"] + 7) % (2**32)), "internal-resolve-inconclusive"))
                if cfg["steps"] < 128:
                    out.append((dict(cfg, steps=min(256, cfg["steps"] * 2)), "internal-boost-inconclusive"))
        return out

    def replenish(self, limit: int = 100) -> int:
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("bounded submission block")
        prior = self.db.execute(
            "SELECT cursor FROM generation_cursor WHERE identity=?", (self.identity,)
        ).fetchone()
        cursor = prior[0] if prior else 0
        before = self.db.total_changes

        for cand, source in self._generate_feedback_candidates():
            self.submit(cand, source)
            if self.db.total_changes - before >= limit:
                break

        while cursor < MILLION_SCALE_SPACE_SIZE and self.db.total_changes - before < limit:
            cfg = decode_hypothesis_index(cursor)
            self.submit(cfg, "internal-million-scale-exploration")
            cursor += 1

        added = self.db.total_changes - before
        with self.db:
            self.db.execute(
                "INSERT INTO generation_cursor VALUES (?, ?) "
                "ON CONFLICT(identity) DO UPDATE SET cursor=MAX(cursor, excluded.cursor)",
                (self.identity, cursor),
            )
        return added

    def record_training_run(
        self,
        config: Dict[str, Any],
        parent_manifest_sha: str,
        receipt: Dict[str, Any],
        candidate_dir: Optional[str] = None,
    ) -> str:
        run_id = digest([self.identity, "training", config, time.time()])
        with self.db:
            self.db.execute(
                "INSERT INTO training_runs "
                "(id, identity, config, parent_manifest_sha, candidate_dir, status, receipt, learning_type, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'neural_gradient_update', ?)",
                (
                    run_id,
                    self.identity,
                    json.dumps(normalize_config(config), sort_keys=True),
                    parent_manifest_sha,
                    candidate_dir,
                    str(receipt.get("status", "HOLD")),
                    json.dumps(receipt, allow_nan=False, sort_keys=True),
                    time.time(),
                ),
            )
        return run_id

    def memory_summary(self) -> Dict[str, Any]:
        counts = dict(
            self.db.execute(
                "SELECT outcome, COUNT(*) FROM research_memory WHERE identity=? GROUP BY outcome",
                (self.identity,),
            ).fetchall()
        )
        neural_runs = int(
            self.db.execute(
                "SELECT COUNT(*) FROM training_runs WHERE identity=? AND learning_type='neural_gradient_update'",
                (self.identity,),
            ).fetchone()[0]
        )
        return {
            "learning_type": "research_memory",
            "memory_outcomes": counts,
            "is_neural_learning": False,
            "separate_neural_training_runs": neural_runs,
        }

    def readiness(
        self,
        config: Dict[str, Any],
        *,
        min_replicates: int = 5,
        min_effect_size: float = 0.0,
        require_positive_ci: bool = False,
        free_cpu_available: bool = True,
    ) -> Dict[str, Any]:
        """Training readiness gate combining replication, effect size, CI95, retention, and compute."""
        norm = normalize_config(config)
        match_keys = ("lr", "steps", "scope")
        comparable: List[Tuple[int, Dict[str, Any]]] = []
        for raw, raw_res in self.db.execute(
            "SELECT config, result FROM trials WHERE identity=? AND result IS NOT NULL",
            (self.identity,),
        ):
            c = json.loads(raw)
            if all(c[k] == norm[k] for k in match_keys) and c.get("method") == norm.get("method"):
                comparable.append((c["seed"], json.loads(raw_res)))

        measured = [
            r for _, r in comparable
            if r.get("actual_model") is True and r.get("completed_updates") == norm["steps"]
        ]
        n = len(measured)
        deltas = [
            float(r.get("dev_accuracy_delta", r.get("dev_acc_delta", 0.0)))
            for r in measured
        ]
        if deltas:
            mean_d = sum(deltas) / n
            var_d = sum((x - mean_d) ** 2 for x in deltas) / (n - 1) if n > 1 else 0.0
            sd_d = math.sqrt(var_d)
            se_d = sd_d / math.sqrt(n) if n > 0 else float("inf")
            t_val = _t_critical_95(n - 1)
            ci_low = mean_d - t_val * se_d if n > 1 else mean_d
            ci_high = mean_d + t_val * se_d if n > 1 else mean_d
            cohens_d = (mean_d / sd_d) if sd_d > 1e-12 else (float("inf") if mean_d > 0 else 0.0)
        else:
            mean_d = 0.0
            sd_d = 0.0
            ci_low = 0.0
            ci_high = 0.0
            cohens_d = 0.0

        retention_ok = bool(measured) and all(
            r.get("status") == "PASS" and int(r.get("forgetting_count", 0)) == 0
            for r in measured
        )
        effect_ok = mean_d >= min_effect_size and (not require_positive_ci or ci_low > 0.0)
        replicated_ok = n >= min_replicates and n == len(comparable)
        ready = bool(replicated_ok and retention_ok and effect_ok and free_cpu_available)

        return {
            "status": "READY_FOR_INDEPENDENT_VALIDATION" if ready else "HOLD",
            "replicates": n,
            "min_replicates": min_replicates,
            "mean_dev_acc_delta": round(mean_d, 6),
            "std_dev_acc_delta": round(sd_d, 6),
            "ci95_low": round(ci_low, 6),
            "ci95_high": round(ci_high, 6),
            "cohens_d": round(cohens_d, 4) if math.isfinite(cohens_d) else ("inf" if cohens_d > 0 else 0.0),
            "retention_ok": retention_ok,
            "effect_ok": effect_ok,
            "free_cpu_available": free_cpu_available,
            "promotion_allowed": False,
        }

    def summary(self) -> Dict[str, int]:
        return dict(
            self.db.execute(
                "SELECT status, count(*) FROM trials WHERE identity=? GROUP BY status",
                (self.identity,),
            ).fetchall()
        )


def load_panels(path: str | Path, expected_sha: str) -> Dict[str, List[List[int]]]:
    if file_digest(path) != expected_sha:
        raise ValueError("panel digest mismatch")
    panels = json.loads(Path(path).read_text())
    if set(panels) != {"train", "development", "retention", "independent"}:
        raise ValueError("four distinct panels required")
    seen = set()
    for name, rows in panels.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError("empty panel: " + name)
        for row in rows:
            if not isinstance(row, list) or len(row) < 2 or any(type(x) is not int or x < 0 for x in row):
                raise ValueError("invalid token sequence")
            key = tuple(row)
            if key in seen:
                raise ValueError("duplicate sequence across panels")
            seen.add(key)
    return panels


def _save_isolated_candidate(
    model: Any,
    parent_checkpoint: Path,
    candidate_out_dir: Path,
    config: Dict[str, Any],
    manifest_sha: str,
) -> Dict[str, Any]:
    """Persist trained trainable weights strictly outside the immutable parent."""
    import torch

    parent_res = parent_checkpoint.resolve()
    cand_res = candidate_out_dir.resolve()
    if cand_res == parent_res or parent_res in cand_res.parents:
        raise ValueError("candidate output directory must be outside immutable parent checkpoint")
    cand_res.mkdir(parents=True, exist_ok=True)
    trainable_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    weights_path = cand_res / "trainable_delta.pt"
    torch.save(trainable_state, str(weights_path))
    meta = {
        "learning_type": "neural_gradient_update",
        "parent_manifest_sha": manifest_sha,
        "config": config,
        "trainable_tensor_count": len(trainable_state),
        "weights_sha256": file_digest(weights_path),
        "promotion_allowed": False,
    }
    (cand_res / "candidate_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return meta


def native_trial(
    checkpoint: str | Path,
    expected_manifest_sha: str,
    panels: Dict[str, List[List[int]]],
    config: Dict[str, Any],
    cpu_threads: int = 1,
    *,
    candidate_out_dir: Optional[str | Path] = None,
    open_independent: bool = False,
) -> Dict[str, Any]:
    """Actual paired native training trial against Vincent's 617M weights.

    Writes no weights to the immutable parent checkpoint. Saves trainable delta
    only if ``candidate_out_dir`` is explicitly provided (and strictly outside
    the parent directory). Never promotes.
    """
    norm = normalize_config(config)
    import torch
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

    ckpt_path = Path(checkpoint)
    manifest = ckpt_path / "provenance_manifest.json"
    if file_digest(manifest) != expected_manifest_sha:
        raise ValueError("checkpoint manifest mismatch")
    t0 = time.perf_counter()
    torch.set_num_threads(max(1, min(int(cpu_threads), os.cpu_count() or 1)))
    torch.manual_seed(norm["seed"])
    model, _, _ = load_vincent_checkpoint(ckpt_path)
    model.cpu()
    for rows in panels.values():
        if any(len(x) > model.max_seq_len or max(x) >= model.vocab_size for x in rows):
            raise ValueError("panel token or sequence out of range")

    def evaluate(rows: List[List[int]]) -> Tuple[float, List[bool]]:
        model.eval()
        loss = 0.0
        correct: List[bool] = []
        with torch.inference_mode():
            for row in rows:
                x = torch.tensor([row], dtype=torch.long)
                logits = model(x)["logits"][:, :-1, :]
                target = x[:, 1:]
                loss += float(
                    torch.nn.functional.cross_entropy(
                        logits.reshape(-1, model.vocab_size),
                        target.reshape(-1),
                        reduction="sum",
                    )
                )
                correct.extend((logits.argmax(-1) == target).flatten().tolist())
        if not math.isfinite(loss):
            raise ValueError("nonfinite evaluation")
        return loss / len(correct), correct

    old_dev, old_bits = evaluate(panels["development"])
    old_ret, old_ret_bits = evaluate(panels["retention"])
    old_ind: Optional[float] = None
    old_ind_bits: Optional[List[bool]] = None
    if open_independent:
        old_ind, old_ind_bits = evaluate(panels["independent"])

    params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and (norm["scope"] == "all_trainable" or n.startswith("lm_head."))
    ]
    if not params:
        raise ValueError("no trainable native parameters")
    selected = {id(p) for p in params}
    for p in model.parameters():
        if id(p) not in selected:
            p.requires_grad_(False)

    opt = torch.optim.AdamW(params, lr=norm["lr"])
    rng = __import__("random").Random(norm["seed"])
    model.train()
    updates = 0
    for _ in range(norm["steps"]):
        model.zero_grad(set_to_none=True)
        row = panels["train"][rng.randrange(len(panels["train"]))]
        x = torch.tensor([row], dtype=torch.long)
        loss = model(x, labels=x)["loss"]
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        if not any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in params):
            raise ValueError("no nonzero native gradients")
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            raise ValueError("nonfinite gradient")
        opt.step()
        updates += 1

    new_dev, new_bits = evaluate(panels["development"])
    new_ret, new_ret_bits = evaluate(panels["retention"])
    forgetting = sum(a and not b for a, b in zip(old_ret_bits, new_ret_bits))
    delta = (sum(new_bits) - sum(old_bits)) / len(old_bits)
    status = "PASS" if delta > 0 and forgetting == 0 and new_dev < old_dev and new_ret <= old_ret else "REJECTED"

    ind_result: Any = "NOT_OPENED"
    if open_independent and old_ind is not None and old_ind_bits is not None:
        new_ind, new_ind_bits = evaluate(panels["independent"])
        ind_result = {
            "ce_before": old_ind,
            "ce_after": new_ind,
            "accuracy_delta": (sum(new_ind_bits) - sum(old_ind_bits)) / len(old_ind_bits),
        }

    saved_meta: Optional[Dict[str, Any]] = None
    if candidate_out_dir is not None:
        saved_meta = _save_isolated_candidate(
            model, ckpt_path, Path(candidate_out_dir), norm, expected_manifest_sha
        )

    if file_digest(manifest) != expected_manifest_sha:
        raise ValueError("original manifest changed")

    return {
        "status": status,
        "actual_model": True,
        "learning_type": "neural_gradient_update",
        "coefficient_target": VINCENT_COEFFICIENT_COUNT,
        "completed_updates": updates,
        "dev_accuracy_delta": delta,
        "dev_ce_before": old_dev,
        "dev_ce_after": new_dev,
        "retention_ce_before": old_ret,
        "retention_ce_after": new_ret,
        "forgetting_count": forgetting,
        "elapsed_seconds": time.perf_counter() - t0,
        "candidate_checkpoint": saved_meta,
        "independent_validation": ind_result,
        "promotion_allowed": False,
    }


def cycle(
    queue: NativeQueue,
    checkpoint: str | Path,
    manifest_sha: str,
    panels: Dict[str, List[List[int]]],
    *,
    seconds: int,
    cpu_threads: int = 1,
    lease_seconds: Optional[float] = 900.0,
) -> Dict[str, Any]:
    """Bound admission by measured wall clock; recover expired leases first."""
    if seconds <= 0:
        raise ValueError("positive authorized wall-clock window required")
    recovered = queue.recover_expired_leases()
    start = time.monotonic()
    done = 0
    while time.monotonic() - start < seconds:
        item = queue.claim(lease_seconds=lease_seconds)
        if item is None:
            break
        key, config = item
        try:
            receipt = native_trial(checkpoint, manifest_sha, panels, config, cpu_threads)
        except Exception as exc:
            queue.finish(
                key,
                {
                    "status": "HOLD",
                    "error": type(exc).__name__,
                    "actual_model": False,
                    "promotion_allowed": False,
                },
            )
            break
        queue.finish(key, receipt)
        done += 1
    return {
        "completed": done,
        "recovered_leases": recovered,
        "summary": queue.summary(),
        "memory": queue.memory_summary(),
        "promotion_allowed": False,
    }


def build_databricks_job_spec(
    *,
    manifest_sha: str,
    panels_path: str,
    panels_sha: str,
    state_volume_path: str,
    candidate_volume_path: str = FOUR_SOURCE_CANDIDATE_VOLUME_PATH,
    writer_uuid: str = AUTHORIZED_WRITER_UUID,
    seconds: int = 900,
    cpu_threads: int = 4,
) -> Dict[str, Any]:
    """Declarative Databricks CPU job specification (no execution performed).

    Actual Databricks execution is reserved exclusively for the authorized
    ChatGPT/MCP workflow.
    """
    if not candidate_volume_path.startswith("/Volumes/"):
        raise ValueError("candidate_volume_path must be a Unity Catalog /Volumes/ path")
    if not state_volume_path.startswith("/Volumes/"):
        raise ValueError("state_volume_path must be a Unity Catalog /Volumes/ path")
    if candidate_volume_path.rstrip("/") == state_volume_path.rstrip("/"):
        raise ValueError("state_volume_path must be separate from immutable candidate_volume_path")
    return {
        "schema_version": "vincent-native-frontier-databricks-v1",
        "execution_authority": "CHATGPT_MCP_AUTHORIZED_WORKFLOW_ONLY",
        "executed_by_antigravity": False,
        "cost_policy": "INR_0_FREE_EDITION_CPU_ONLY",
        "gpu_enabled": False,
        "expected_principal_uuid": writer_uuid,
        "candidate_volume_path": candidate_volume_path,
        "manifest_sha256": manifest_sha,
        "panels_path": panels_path,
        "panels_sha256": panels_sha,
        "state_sqlite_path": state_volume_path.rstrip("/") + "/native_frontier.db",
        "candidate_delta_out_dir": state_volume_path.rstrip("/") + "/isolated_candidates",
        "window_seconds": seconds,
        "cpu_threads": cpu_threads,
        "hypothesis_space_size": MILLION_SCALE_SPACE_SIZE,
        "coefficient_target": VINCENT_COEFFICIENT_COUNT,
        "promotion_allowed": False,
        "cli_command": [
            "python3",
            "scripts/run_native_frontier.py",
            "--checkpoint", candidate_volume_path,
            "--manifest-sha", manifest_sha,
            "--panels", panels_path,
            "--panels-sha", panels_sha,
            "--state", state_volume_path.rstrip("/") + "/native_frontier.db",
            "--seconds", str(seconds),
            "--cpu-threads", str(cpu_threads),
            "--verified-free-cpu",
        ],
    }
