"""Admission and supervised preparation for bounded, pinned V11 corpora."""

from collections import Counter, defaultdict
import hashlib
import re
import unicodedata

from vincent.v11_research.ledger_audit import verify_admission_gate

from .v10_resume import digest
from .v11_benchmarks import score_v11_benchmark_task
from .v11_distillation import DistilledExample

SPLITS = ("train", "replay", "validation", "heldout")
DOMAINS = {
    "exact_math": "math_and_logic",
    "financial_invariant": "trading_and_finance",
    "logic_and_constraint": "math_and_logic",
}
_MAX_ROWS = 4096
_MAX_TEXT = 1024


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _fingerprint(text):
    text = normalize(text)
    if len(text) < 36:
        return text, frozenset()
    return text, frozenset(text[i:i + 5] for i in range(len(text) - 4))


def _checked_text(value):
    if (not isinstance(value, str) or not 0 < len(value) <= _MAX_TEXT
            or not value.strip() or "<|" in value or any(ord(c) < 32 and c not in "\n\t" for c in value)):
        raise ValueError("Invalid corpus text or reserved role marker")
    return value


def _admit(corpus, corpus_sha256, rights, rights_sha256):
    revision = corpus["revision"]
    if (corpus["schema"] != "vincent-v11-supervised-corpus-v1"
            or rights["schema"] != "vincent-v11-dataset-rights-v1"
            or rights["dataset"] != corpus["dataset"] or rights["revision"] != revision
            or not re.fullmatch("[0-9a-f]{40}", revision) or rights["corpus_sha256"] != corpus_sha256
            or rights["scope"] != "training-and-evaluation"
            or not re.fullmatch(r"[A-Za-z0-9.+-]{2,80}", rights["license"])):
        raise ValueError("Dataset rights must bind the registered repository, revision, purpose and exact corpus")
    verify_admission_gate(corpus["dataset"], signed_admission_receipts={
        corpus["dataset"]: {"training_approved": rights.get("training_approved"),
                            "rights_receipt_sha256": rights_sha256}
    })


def _check_duplicates(rows):
    # A high-overlap pair must share a shingle. Index postings avoid comparing
    # unrelated rows while retaining global checks across every split.
    exact = {}
    groups = {}
    postings = defaultdict(list)
    prior = {}
    dropped = set()
    comparisons = 0
    for row in rows:
        ident, split, group = row["id"], row["split"], row["group"]
        if groups.setdefault(group, split) != split:
            raise ValueError("Corpus group crosses split boundaries")
        text, shingles = _fingerprint(row["prompt"])
        if text in exact:
            others = {exact[text]}
        else:
            others = set()
            for shingle in shingles:
                others.update(postings[shingle])
        comparisons += len(others)
        if comparisons > 1_000_000:
            raise ValueError("Corpus near-duplicate comparison budget exhausted")
        for other in sorted(others):
            prev, bits = prior[other]
            matches = text == normalize(prev["prompt"])
            if not matches and bits and shingles:
                overlap = len(bits & shingles)
                matches = 10 * overlap >= 9 * (len(bits) + len(shingles) - overlap)
            if matches:
                if split != prev["split"]:
                    raise ValueError("Corpus duplicate or near-duplicate crosses split boundaries")
                if text == normalize(prev["prompt"]) and normalize(row["response"]) != normalize(prev["response"]):
                    raise ValueError("Conflicting labels on a duplicate prompt")
                dropped.add(ident)
        prior[ident] = row, shingles
        exact.setdefault(text, ident)
        for shingle in shingles:
            postings[shingle].append(ident)
    return dropped


def prepare_supervised_corpus(corpus, rights, tokenizer, *, corpus_sha256, rights_sha256, max_seq_len, seed):
    """Verify operator-pinned inputs and make reproducible, disjoint student splits."""
    _admit(corpus, corpus_sha256, rights, rights_sha256)
    if corpus["tokenizer_sha256"] != tokenizer.sha256():
        raise ValueError("Corpus tokenizer identity mismatch")
    rows = corpus["records"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_ROWS:
        raise ValueError("Corpus exceeds bounded record count")
    rows = sorted(rows, key=lambda row: row["id"])
    seen = set()
    buckets = defaultdict(list)
    quality = Counter()
    checked = []
    for row in rows:
        ident, split = row["id"], row["split"]
        if (split not in SPLITS or ident in seen or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", ident)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["group"])):
            raise ValueError("Invalid or duplicate corpus ID, group or split")
        seen.add(ident)
        prompt, response = _checked_text(row["prompt"]), _checked_text(row["response"])
        spec = row["spec"]
        domain = DOMAINS.get(spec["verifier"])
        if domain is None:
            raise ValueError("Corpus answer requires a supported deterministic verifier")
        scored = score_v11_benchmark_task(
            {"id": ident, "domain": domain, "prompt": prompt, "spec": spec}, response, None
        )
        if not scored["passed"] or scored["score"] != 1.0:
            raise ValueError("Corpus answer failed independent check")
        encoded = tokenizer.encode_chat(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            max_length=max_seq_len,
        )
        if encoded is None:
            raise ValueError("Corpus record exceeds context or has no assistant supervision")
        count = len(encoded["input_ids"])
        difficulty = "short" if count <= 64 else "medium" if count <= 128 else "long"
        quality[f"{split}/{domain}/{difficulty}"] += 1
        checked.append((row, domain, difficulty, encoded))

    dropped = _check_duplicates(rows)
    result = {split: [] for split in SPLITS}
    for row, domain, difficulty, encoded in checked:
        if row["id"] in dropped:
            continue
        example = DistilledExample(
            sample_id=row["id"], split=row["split"], prompt=row["prompt"], target_response=row["response"],
            expected_answer=None, input_ids=encoded["input_ids"], labels=encoded["labels"],
            prompt_tokens=encoded["prompt_tokens"], supervised_tokens=encoded["supervised_tokens"],
            kd_ids=[], kd_probs=[], kd_weights=[], mean_mapped_mass=0.0, mean_teacher_jsd=0.0, active_teachers=(),
        )
        buckets[(row["split"], domain, difficulty)].append(example)

    # Keep validation and held-out intact. Cap larger training/replay strata at
    # twice the smallest populated stratum, with no oversampling of rare rows.
    for split in SPLITS:
        strata = [group for (s, _, _), group in sorted(buckets.items()) if s == split]
        if not strata:
            raise ValueError(f"SFT corpus requires a nonempty {split} split")
        limit = 2 * min(map(len, strata))
        for group in strata:
            if split in ("train", "replay"):
                group = sorted(group, key=lambda e: hashlib.sha256(f"{seed}:{e.sample_id}".encode()).digest())[:limit]
            result[split].extend(group)

    audit = {
        "corpus_sha256": corpus_sha256, "rights_sha256": rights_sha256,
        "tokenizer_sha256": tokenizer.sha256(), "verified_rows": len(rows),
        "duplicates_excluded": len(dropped), "before_balance": dict(quality),
        "retained": {split: len(group) for split, group in result.items()},
        "selection_sha256": digest({split: [e.sample_id for e in group] for split, group in result.items()}),
        "quality_checks": {"answer_valid": 1.0, "rights_pinned": 1.0, "split_isolation": 1.0},
        "difficulty_proxy": "student token count",
    }
    return result, audit
