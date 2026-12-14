"""Private V9 preparation diagnostics. Never export rows or authorize training.

Run via python -m vincent.neural_fusion.v9_dataset_quarantine.
Finance schemas observed 2026-12-14 at https://huggingface.co/datasets/{repo}.
Card observations are not immutable training rights or verified shard counts.
"""
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .frontier_datasets import registered_primary_phases

GEMINI = "xtools-at/Gemini-4-Hydrogen-Finance-2350x"
FINO = "TheFinAI/Fino1_Reasoning_Path_FinQA_v2"
COT = "TheFinAI/FinCoT"
FINANCE = {
    GEMINI: ("other", ["Gemini output rights", "publisher grant"]),
    FINO: ("CC BY 4.0", ["gated", "six upstream datasets", "GPT-4o terms"]),
    COT: ("CC BY-NC-SA 4.0", ["gated", "noncommercial", "seven upstream datasets", "GPT-4o terms"]),
}


def readiness():
    phases = registered_primary_phases()
    path = Path(__file__).with_name("dataset_evidence_receipt_2026-12-13.json")
    rows = json.loads(path.read_text())["sources"]
    if len(phases) != 29 or len(rows) != 29 or {r["repo"] for r in rows} != set(phases):
        raise ValueError("Registry and evidence do not match one-to-one")
    if {r for r in phases if phases[r] == 1} != set(FINANCE):
        raise ValueError("Review changed finance registry")
    for row in rows:
        repo = row["repo"]
        row.update(phase=phases[repo], admitted=False)
        if repo in FINANCE:
            row["card_license"], row["additional_checks"] = FINANCE[repo]
            row["card_url"] = "https://huggingface.co/datasets/" + repo
        else:
            row["general_phase_locked"] = True
    return sorted(rows, key=lambda r: (r["phase"], r["repo"]))


def clean(value):
    if not isinstance(value, str) or not value.strip() or "<|vincent_" in value:
        raise ValueError("Invalid text")
    return value.strip()


def pair(repo, split, row):
    # Never silently convert rejected responses or generated rationales to labels.
    if (repo, split) == (FINO, "train"):
        return clean(row["Open-ended Verifiable Question"]), clean(row["Ground-True Answer"])
    if (repo, split) == (COT, "SFT"):
        return clean(row["Question"]), clean(row["Final_response"])
    if (repo, split) == (GEMINI, "train"):
        user, assistant = row["messages"]
        if user["role"] == "user" and assistant["role"] == "assistant":
            return clean(user["content"]), clean(assistant["content"])
    raise ValueError("Unsupported source, split or role")


def identity(text):
    norm = " ".join(unicodedata.normalize("NFKC", clean(text)).casefold().split())
    return hashlib.sha256(norm.encode()).hexdigest()


def inspect_samples(samples, protected_prompts, tokenizer):
    """Bounded authorized samples only. Exact normalized overlap is a lower bound.

    Group by prompt across publishers. Quarantine conflicts and all copies of
    protected questions. Partition counts are provisional, never training input.
    """
    protected = {identity(prompt) for prompt in protected_prompts}
    if not protected:
        raise ValueError("Missing protected prompts")
    groups = defaultdict(list)
    counts = Counter()
    for index, (repo, split, row) in enumerate(samples):
        if index >= 10000:
            raise ValueError("Sample cap exceeded")
        try:
            question, answer = pair(repo, split, row)
        except (ValueError, KeyError, TypeError):
            counts["invalid_or_locked"] += 1
            continue
        key = identity(question)
        if key in protected:
            counts["protected"] += 1
            continue
        groups[key].append((question, answer))
    for key, copies in groups.items():
        if len({answer for _, answer in copies}) != 1:
            counts["conflict"] += len(copies)
            continue
        counts["duplicate"] += len(copies) - 1
        question, answer = min(copies)
        encoded = tokenizer.encode_chat([{"role": "user", "content": question},
                                         {"role": "assistant", "content": answer}], max_length=512)
        if encoded is None:
            counts["overlength"] += 1
            continue
        bucket = int(key, 16) % 100
        counts["validation" if bucket < 5 else "test" if bucket < 10 else "train"] += 1
        counts["tokens"] += len(encoded["input_ids"])
    return {"counts": dict(counts), "tokenizer_sha256": tokenizer.sha256(),
            "admitted": False, "contamination_clearance": False}


if __name__ == "__main__":
    print(json.dumps(readiness(), indent=2))
