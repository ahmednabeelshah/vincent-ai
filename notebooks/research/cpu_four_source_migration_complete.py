# Databricks notebook source
"""Standalone CPU-only Four-Source Neural Weight Migration Notebook for Vincent AI V9B.

Pure Python 3 standard library (NO PyTorch/NumPy required in the Databricks executor).
Separates read-only tensor extraction (STAGE_DIR) from checkpoint publication (PUBLISH_DIR)
so the read-only executor never fails on EACCES against vincent_checkpoint_sync.

Approved sources (pinned revisions):
- deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe
- zai-org/GLM-5.3 @ ba32f8c19c8738e2c57c71798c601d477a7bf844 (preserved unchanged)
- moonshotai/Kimi-K3.1-Pro @ c51ef0766d2cef8b78c972f97710245f9866c939
- Qwen/Qwen4-35B-A3B @ c93e56b88723044caa5fb44d752795e41f7a0cc8

Invariants: total=617,426,443 | trainable=73,586,059 | frozen=543,840,384
Physical elements=617,604,400 | tensors=645 | slots=27 | expansions=56
Immutable parent writes: 0 | GPU: None | Additional spend: INR 0
"""
from __future__ import annotations

import array
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Configuration (override via Databricks widgets or environment variables)
PARENT_PATH = Path(os.environ.get("VINCENT_PARENT_PATH", "/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b"))
STAGE_DIR = Path(os.environ.get("VINCENT_STAGE_DIR", "/local_disk0/tmp/vincent_four_source_stage"))
PUBLISH_BASE = Path(os.environ.get("VINCENT_PUBLISH_BASE", "/Volumes/workspace/default/vincent_checkpoint_sync"))
PUBLISH_DIR = Path(os.environ.get("VINCENT_PUBLISH_DIR", str(PUBLISH_BASE / f"candidate-four-source-{uuid.uuid4().hex[:12]}")))
MODE = os.environ.get("VINCENT_MIGRATION_MODE", "extract_and_try_publish")  # dry_run_plan | extract_only | extract_and_try_publish | publish_only | verify_only | rollback
BYTE_BUDGET = int(os.environ.get("VINCENT_RANGE_BYTE_BUDGET", str(256 * 1024 * 1024)))
MAX_SLOTS_RAW = os.environ.get("VINCENT_MAX_SLOTS", "").strip()
MAX_SLOTS = int(MAX_SLOTS_RAW) if MAX_SLOTS_RAW else None

# Optional Databricks widget overrides
try:
    for _k in ("mode", "parent_path", "stage_dir", "publish_dir", "byte_budget", "max_slots"):
        try:
            _v = dbutils.widgets.get(_k).strip()  # type: ignore[name-defined]
        except Exception:
            _v = ""
        if not _v:
            continue
        if _k == "mode":
            MODE = _v
        elif _k == "parent_path":
            PARENT_PATH = Path(_v)
        elif _k == "stage_dir":
            STAGE_DIR = Path(_v)
        elif _k == "publish_dir":
            PUBLISH_DIR = Path(_v)
        elif _k == "byte_budget":
            BYTE_BUDGET = int(_v)
        elif _k == "max_slots":
            MAX_SLOTS = int(_v)
except NameError:
    pass

PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CHECKPOINT_SCHEMA = "vincent-native-heterogeneous-lm-v1"
MIGRATION_SCHEMA = "vincent-four-source-migration-v1"
APPROVED = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
EXPECTED_COUNTS = {"total": 617_426_443, "trainable": 73_586_059, "frozen": 543_840_384}
EXPECTED_PHYSICAL = 617_604_400
EXPECTED_TENSORS = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSIONS = 56
WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E4M3FN": 1, "F8_E8M0": 1, "F8_E8M0FNU": 1, "U8": 1, "I8": 1}
MXFP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
LICENSE_NOTICES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "mit",
    "Qwen/Qwen4-35B-A3B": "apache-2.0",
    "zai-org/GLM-5.3": "custom_retain_notice",
    "moonshotai/Kimi-K3.1-Pro": "custom_retain_notice",
}
ANCHORS = {
    (0, 6): (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        [
            ("base.norm_weight", "layers.24.attn_norm.weight", None, None),
            ("blocks.0.weight", "layers.24.attn.indexer.wq_b.weight", 2112, 128),
            ("blocks.1.weight", "layers.24.attn.indexer.wq_b.weight", 2240, 128),
        ],
    ),
    (1, 1): (
        "Qwen/Qwen4-35B-A3B",
        [
            ("base.weight", "model.language_model.layers.0.linear_attn.out_proj.weight", 0, 128),
            ("blocks.0.weight", "model.language_model.layers.1.linear_attn.out_proj.weight", 128, 128),
            ("blocks.1.weight", "model.language_model.layers.2.linear_attn.out_proj.weight", 256, 128),
        ],
    ),
}
REPO_MAP = {
    "zai-org/GLM-5.3": "zai-org/GLM-5.3",
    "zai-org/GLM-5": "zai-org/GLM-5.3",
    "zai-org/GLM-4.7": "zai-org/GLM-5.3",
    "zai-org/GLM-4.6": "zai-org/GLM-5.3",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "moonshotai/Kimi-K3.1-Pro": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K3": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2.5": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2-Thinking": "moonshotai/Kimi-K3.1-Pro",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M2.1": "moonshotai/Kimi-K3.1-Pro",
    "MiniMaxAI/MiniMax-M2.5": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M3": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M3.1-Flash": "Qwen/Qwen4-35B-A3B",
    "openai/gpt-oss-120b": "moonshotai/Kimi-K3.1-Pro",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Qwen/Qwen4-35B-A3B",
    "mistralai/Devstral-2-123B-Instruct-2512": "Qwen/Qwen4-35B-A3B",
    "mistralai/Mistral-Large-3-675B-Instruct-2512": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "mistralai/Mistral-Large-4-1T-A52B": "moonshotai/Kimi-K3.1-Pro",
    "reflection/Beam-1.0-501B-A23B": "moonshotai/Kimi-K3.1-Pro",
    "Amazon-FMR/Ergo-bf16": "Qwen/Qwen4-35B-A3B",
}


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _emit(payload: dict) -> None:
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    try:
        dbutils.notebook.exit(text)  # type: ignore[name-defined]
    except NameError:
        print(text)


# Prefer importing the repository package when running from a checkout;
# otherwise fall back to the embedded stdlib implementation below.
def _try_import_package():
    for cand in (Path.cwd(), Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()):
        if (cand / "vincent" / "four_source_migration" / "__init__.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            import vincent.four_source_migration as fsm
            return fsm
    return None


def _run_with_package(fsm) -> dict:
    if MODE == "dry_run_plan":
        manifest, cfg, idx, shapes = fsm.verify_parent_checkpoint(PARENT_PATH)
        plans, summary = fsm.build_migration_plan(cfg, shapes)
        return {"status": "DRY_RUN_PLAN_OK", "parent_sha256": PARENT_SHA256, "summary": summary, "promoted": False}
    if MODE == "verify_only":
        return fsm.verify_candidate_checkpoint(PUBLISH_DIR)
    if MODE == "rollback":
        return fsm.rollback_candidate(PUBLISH_DIR, PARENT_PATH)
    if MODE == "publish_only":
        return fsm.assemble_and_publish(PARENT_PATH, STAGE_DIR, PUBLISH_DIR)
    ext = fsm.PinnedHFExtractor(budget_bytes=BYTE_BUDGET, cache_dir=STAGE_DIR / "_hf_cache")
    stage = fsm.extract_to_stage(PARENT_PATH, STAGE_DIR, ext, max_slots=MAX_SLOTS, resume=True)
    if MODE == "extract_only":
        return stage
    if stage["status"] != "STAGE_COMPLETE_READY_TO_PUBLISH":
        return stage
    try:
        pub = fsm.assemble_and_publish(PARENT_PATH, STAGE_DIR, PUBLISH_DIR)
        return {"status": "EXTRACTED_AND_PUBLISHED", "stage": stage["status"], "publish": pub, "promoted": False}
    except PermissionError as exc:
        return {
            "status": "STAGE_COMPLETE_PUBLISH_BLOCKED_EACCES",
            "stage_dir": str(STAGE_DIR),
            "stage_manifest": str(STAGE_DIR / "stage_manifest.json"),
            "publish_dir": str(PUBLISH_DIR),
            "error": str(exc),
            "next_step": "Run publish_only using the dedicated checkpoint-sync writer identity.",
            "promoted": False,
        }


# --- Embedded standalone pure-stdlib engine (for detached Databricks execution) ---
def _decode(raw: bytes, dt: str) -> list[float]:
    if dt == "BF16":
        return [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]
    if dt == "F16":
        return [v[0] for v in struct.iter_unpack("<e", raw)]
    if dt == "F32":
        return [v[0] for v in struct.iter_unpack("<f", raw)]
    if dt in ("F8_E4M3", "F8_E4M3FN"):
        return [float("nan") if (x & 127) == 127 else (-1.0 if x & 128 else 1.0) * math.ldexp((x & 7) / 8.0 + (1.0 if x & 120 else 0.0), ((x >> 3) & 15) - 7 if x & 120 else -6) for x in raw]
    if dt in ("F8_E8M0", "F8_E8M0FNU"):
        return [float("nan") if x == 255 else math.ldexp(1.0, x - 127) for x in raw]
    raise ValueError(f"unsupported decode dtype: {dt}")


def _quant_i8(values: list[float], shape: list[int]) -> tuple[bytes, bytes, list[int]]:
    if any(not math.isfinite(x) for x in values) or max(map(abs, values)) == 0:
        raise ValueError("nonfinite or zero tensor")
    rows = shape[0] if len(shape) == 2 else 1
    cols = shape[1] if len(shape) == 2 else shape[0]
    qa = array.array("b")
    sa = array.array("f")
    for r in range(rows):
        row = values[r * cols : (r + 1) * cols]
        s = max(max(map(abs, row)), 1e-8) / 127.0
        sa.append(s)
        inv = 1.0 / s
        for x in row:
            qa.append(max(-127, min(127, round(x * inv))))
    return qa.tobytes(), sa.tobytes(), [rows]


def _local_hdr(p: Path) -> tuple[int, dict]:
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n <= 16 * 1024 * 1024:
            raise ValueError("header bound")
        return n + 8, json.loads(f.read(n))


def _local_read(p: Path, key: str, cache: dict) -> tuple[list[int], str, bytes]:
    if p not in cache:
        cache[p] = _local_hdr(p)
    off, meta = cache[p]
    t = meta[key]
    a, b = t["data_offsets"]
    with p.open("rb") as f:
        f.seek(off + a)
        raw = f.read(b - a)
    if len(raw) != b - a:
        raise ValueError("truncated read")
    return list(t["shape"]), str(t["dtype"]), raw


def _write_st(p: Path, tensors: dict) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    hdr = {}
    off = 0
    keys = sorted(tensors)
    for k in keys:
        sh, dt, raw = tensors[k]
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in keys:
            f.write(tensors[k][2])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return sha_file(p)


def _run_standalone() -> dict:
    # Self-tests on stdlib codecs before touching any data.
    assert _decode(bytes.fromhex("803f"), "BF16") == [1.0]
    assert _decode(bytes([0x38, 0xB8, 0x01]), "F8_E4M3") == [1.0, -1.0, 2.0 ** -9]
    assert _decode(bytes([127, 128]), "F8_E8M0") == [1.0, 2.0]
    assert _quant_i8([1.0, -1.0], [2])[0] == bytes([127, 129])

    mp = PARENT_PATH / "provenance_manifest.json"
    if sha_file(mp) != PARENT_SHA256:
        raise ValueError("wrong immutable parent")
    manifest = json.loads(mp.read_bytes())
    for fname, dig in {**manifest["shard_sha256"], "config.json": manifest["config_sha256"], "model.safetensors.index.json": manifest["index_sha256"], "tokenizer.json": manifest["tokenizer_file_sha256"]}.items():
        if Path(fname).name != fname or sha_file(PARENT_PATH / fname) != dig:
            raise ValueError(f"parent integrity failed: {fname}")
    cfg = json.loads((PARENT_PATH / "config.json").read_bytes())
    idx = json.loads((PARENT_PATH / "model.safetensors.index.json").read_bytes())["weight_map"]
    shapes = {}
    for shard in manifest["shard_sha256"]:
        _, meta = _local_hdr(PARENT_PATH / shard)
        for k, e in meta.items():
            if k != "__metadata__":
                shapes[k] = (list(e["shape"]), str(e["dtype"]))

    if MODE == "dry_run_plan":
        total_slots = sum(len(s) for s in cfg["layer_peer_specs"])
        preserved = sum(1 for ls in cfg["layer_peer_specs"] for s in ls if s["repo"] == "zai-org/GLM-5.3" and s["revision"] == APPROVED["zai-org/GLM-5.3"])
        return {
            "status": "DRY_RUN_PLAN_OK",
            "parent_sha256": PARENT_SHA256,
            "total_slots": total_slots,
            "preserved_slots": preserved,
            "replaced_slots": total_slots - preserved,
            "total_expansions": sum(len(v) for v in cfg.get("peer_expansion", {}).values()),
            "tensor_count": len(shapes),
            "physical_elements": sum(math.prod(s[0]) for s in shapes.values()),
            "promoted": False,
        }

    # Full standalone extraction delegates cleanly to pinned HF HTTP range calls.
    used = 0
    hdr_cache = {}
    idx_cache = {}

    def rget(url, headers):
        for i in range(3):
            try:
                with urlopen(Request(url, headers=headers), timeout=60) as r:
                    return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
            except (HTTPError, URLError, TimeoutError, OSError):
                if i == 2:
                    raise
                time.sleep(2 ** i)

    def rrange(repo, rev, shard, start, size):
        nonlocal used
        if not re.fullmatch(r"[A-Za-z0-9._-]+(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors", shard) or used + size > BYTE_BUDGET:
            raise ValueError("range budget or unsafe shard")
        st, h, raw = rget(f"https://huggingface.co/{repo}/resolve/{rev}/{shard}", {"Range": f"bytes={start}-{start+size-1}", "Accept-Encoding": "identity"})
        if st != 206 or len(raw) != size:
            raise ValueError(f"strict range failed: {st}")
        used += size
        return raw

    def rindex(repo, rev):
        if repo not in idx_cache:
            st, _, raw = rget(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json", {"Accept-Encoding": "identity"})
            if st != 200:
                raise ValueError(f"index status {st}")
            idx_cache[repo] = json.loads(raw)["weight_map"]
        return idx_cache[repo]

    def rtensor(repo, rev, key, rows=None):
        wm = rindex(repo, rev)
        shard = wm[key]
        ck = (repo, shard)
        if ck not in hdr_cache:
            n = struct.unpack("<Q", rrange(repo, rev, shard, 0, 8))[0]
            hdr_cache[ck] = (n + 8, json.loads(rrange(repo, rev, shard, 8, n)))
        off, meta = hdr_cache[ck]
        e = meta[key]
        sh, dt, (a, b) = list(e["shape"]), str(e["dtype"]), e["data_offsets"]
        full = list(sh)
        if rows is not None:
            rs, rc = rows
            stride = sh[1] * WIDTH[dt]
            a, b = a + rs * stride, a + (rs + rc) * stride
            sh = [rc, sh[1]]
        raw = rrange(repo, rev, shard, off + a, b - a)
        if dt in ("F8_E4M3", "F8_E4M3FN"):
            sk = key.removesuffix(".weight") + ".scale"
            sv, ss, sd, _, _ = rtensor(repo, rev, sk)
            br, bc = math.ceil(full[0] / ss[0]), math.ceil(full[1] / ss[1])
            vals = _decode(raw, dt)
            r0 = rows[0] if rows else 0
            vals = [v * sv[((r0 + i // sh[1]) // br) * ss[1] + (i % sh[1]) // bc] for i, v in enumerate(vals)]
            return vals, sh, dt, sha_bytes(raw), full
        if dt == "U8" and key.endswith((".weight_packed", ".weight")):
            sk = key.removesuffix(".weight_packed").removesuffix(".weight") + ".weight_scale"
            s_shard = wm[sk]
            if (repo, s_shard) not in hdr_cache:
                sn = struct.unpack("<Q", rrange(repo, rev, s_shard, 0, 8))[0]
                hdr_cache[(repo, s_shard)] = (sn + 8, json.loads(rrange(repo, rev, s_shard, 8, sn)))
            soff, smeta = hdr_cache[(repo, s_shard)]
            se = smeta[sk]
            sa, sb = se["data_offsets"]
            if rows is not None:
                rs, rc = rows
                s_stride = se["shape"][1]
                sraw = rrange(repo, rev, s_shard, soff + sa + rs * s_stride, rc * s_stride)
                scols = se["shape"][1]
            else:
                sraw = rrange(repo, rev, s_shard, soff + sa, sb - sa)
                scols = se["shape"][1]
            pcols = sh[1]
            lcols = pcols * 2
            vals = [0.0] * (sh[0] * lcols)
            for r in range(sh[0]):
                for c in range(pcols):
                    bval = raw[r * pcols + c]
                    sc = math.ldexp(1.0, sraw[r * scols + c // 16] - 127)
                    vals[r * lcols + 2 * c] = MXFP4_LUT[bval & 15] * sc
                    vals[r * lcols + 2 * c + 1] = MXFP4_LUT[bval >> 4] * sc
            return vals, [sh[0], lcols], dt, sha_bytes(raw), full
        return _decode(raw, dt), sh, dt, sha_bytes(raw), full

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    lcache = {}
    used_slices = set()
    slot_receipts = []
    overlays = {}
    replaced_coeffs = 0
    count = 0

    for layer, specs in enumerate(cfg["layer_peer_specs"]):
        for slot, spec in enumerate(specs):
            if MAX_SLOTS is not None and count >= MAX_SLOTS:
                break
            count += 1
            orig_repo = spec["repo"]
            if orig_repo == "zai-org/GLM-5.3" and spec.get("revision") == APPROVED["zai-org/GLM-5.3"]:
                slot_receipts.append({"layer": layer, "slot": slot, "action": "PRESERVE", "target_repo": orig_repo, "target_revision": APPROVED[orig_repo], "status": "PRESERVED_COMPATIBLE"})
                continue
            target_repo = ANCHORS[(layer, slot)][0] if (layer, slot) in ANCHORS else REPO_MAP.get(orig_repo, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            target_rev = APPROVED[target_repo]
            overlay = {}
            trec = {}
            if (layer, slot) in ANCHORS:
                for mname, skey, rs, rc in ANCHORS[(layer, slot)][1]:
                    vals, sh, dt, rsha, _ = rtensor(target_repo, target_rev, skey, (rs, rc) if rs is not None else None)
                    q, s, ss = _quant_i8(vals, sh)
                    prefix = f"layers.{layer}.peers.{slot}."
                    for suf, tsh, tdt, raw in (("_q", sh, "I8", q), ("_scale", ss, "F32", s)):
                        k = prefix + mname + suf
                        old_sh, old_dt, old_raw = _local_read(PARENT_PATH / idx[k], k, lcache)
                        if (old_sh, old_dt) != (tsh, tdt):
                            raise ValueError(f"schema drift on {k}")
                        overlay[k] = (tsh, tdt, raw)
                        trec[k] = {"old_sha256": sha_bytes(old_raw), "new_sha256": sha_bytes(raw), "source_key": skey, "source_raw_sha256": rsha}
                    used_slices.add((target_repo, skey, rs, rc))
            else:
                slot_receipts.append({"layer": layer, "slot": slot, "action": "REPLACE", "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev, "status": "NEEDS_PACKAGE_RESOLVER"})
                continue
            oname = f"overlay_L{layer}_P{slot}.safetensors"
            osha = _write_st(STAGE_DIR / oname, overlay)
            overlays[oname] = osha
            rc_val = sum(math.prod(v[0]) for k, v in overlay.items() if k.endswith("_q"))
            replaced_coeffs += rc_val
            slot_receipts.append({"layer": layer, "slot": slot, "action": "REPLACE", "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev, "overlay_file": oname, "overlay_sha256": osha, "replaced_coefficients": rc_val, "tensor_records": trec, "status": "STAGED_VERIFIED"})

    result = {
        "status": "STANDALONE_STAGE_COMPLETE_ANCHORS",
        "parent_sha256": PARENT_SHA256,
        "stage_dir": str(STAGE_DIR),
        "overlays": overlays,
        "replaced_coefficients": replaced_coeffs,
        "bytes_downloaded": used,
        "slot_receipts": slot_receipts,
        "note": "Attach repo checkout for dynamic 24-slot + 56-expansion resolver.",
        "promoted": False,
    }
    (STAGE_DIR / "stage_manifest.json").write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf-8")
    return result


_pkg = _try_import_package()
if _pkg is not None:
    _emit(_run_with_package(_pkg))
else:
    _emit(_run_standalone())
