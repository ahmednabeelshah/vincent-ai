"""Round 6 training-only curriculum and private quality audit.

The independent challenge is never loaded here. No network, discovery, external
dataset admission, or grading-policy changes. Only the audit dict may leave
private custody. The source-generated tasks are development diagnostics.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import math
import random
import re
import unicodedata

from experiments.v9b_engine.resources import require
from experiments.v9b_r3.round45_data_boundary import signatures as screen_keys
from experiments.v9b_engine.workload import digest
from experiments.v9b_round5.curriculum import Row, keys, make_row
from experiments.v9b_round5.scope import require_fixture_scope
from vincent.neural_fusion.numerical_composition import route
from vincent.neural_fusion.vincent_native.generated_references import round_4
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def _masked(prompt):
    tokens = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?|[+*/=<>%\-]", prompt)
    require(tokens, "empty task")
    return tuple("#" if t[0].isdigit() else t for t in tokens)


def _windows(tokens, n):
    return {tokens[i:i+n] for i in range(len(tokens) - n + 1)}


class _Protected:
    """R5 semantic keys and R2 masked n-grams for known development panels."""

    def __init__(self, prompts):
        require(1 <= len(prompts) <= 512, "missing or oversized protected panel")
        self.keys, self.templates, self.windows = set(), set(), set()
        self.index, self.trigrams = defaultdict(set), []
        for prompt in prompts:
            text = _normalize(prompt)
            self.keys.update(keys(text))
            tokens = _masked(text)
            if tokens in self.templates:
                continue
            self.templates.add(tokens)
            self.windows.update(_windows(tokens, 8))
            grams = _windows(tokens, 3)
            for g in grams:
                self.index[g].add(len(self.trigrams))
            self.trigrams.append(grams)

    def hits(self, text, signatures):
        if self.keys.intersection(signatures):
            return True
        tokens = _masked(text)
        if tokens in self.templates or self.windows.intersection(_windows(tokens, 8)):
            return True
        grams = _windows(tokens, 3)
        for i in {i for g in grams for i in self.index.get(g, ())}:
            other = self.trigrams[i]
            if 4 * len(grams & other) >= 3 * len(grams | other):
                return True
        return False


def capacity(seed=261220):
    """Two nonce settlement codes, transferred to new balances and contexts.

    Only single-operation demonstrations are supplied. Each test operand is
    outside the teaching band. The order-swaps and boundary cases are paired.
    """
    require(type(seed) is int and 0 <= seed < 2**63, "invalid task seed")
    rng = random.Random(digest(["settlement-v1", seed]))
    codes = rng.sample(["".join(s) for s in ("VEKO", "ZULI", "RANU", "LOPI",
                                             "TAMU", "FENO", "KUBI", "SAJO")], 2)
    delta, factor = rng.randint(2, 7), rng.randint(2, 4)
    lessons, tasks = [], []

    def answer(x, order):
        # Check against repeated unit postings independently of the closed form.
        result = x
        for op in order:
            result = result + delta if op == 0 else result * factor
        check = x * (factor ** order.count(1))
        if 0 in order:
            check += delta * (factor if order == (0, 1) else 1)
        require(check == result, "settlement oracle drift")
        return result

    def probe(family, question, expected):
        prompt = question + " Return an integer on an ANSWER: line."
        tasks.append(dict(id=digest(prompt), panel="settlement_transfer", family=family,
                          prompt=prompt, expected=str(expected)))

    for op, code in enumerate(codes):
        for x in range(1, 11):
            q = f"Paper account with {x} credits. Apply {code}. New balance? Final ANSWER: line only."
            value = answer(x, (op,))
            lessons.append(dict(
                id=digest(q),
                messages=[dict(role="user", content=q), dict(role="assistant", content=f"ANSWER: {value}")],
                provenance=dict(source_kind="generated_reference", split="train",
                                family=f"rule_{op}", exact_answer=str(value))))
        for x in (43, 47, 53, 59):
            probe(f"rule_{op}", f"What does {code} leave after settlement of {x} credits?", answer(x, (op,)))
    for x in (61, 67):
        for order in ((0, 1), (1, 0)):
            a, b = (codes[i] for i in order)
            probe("composition", f"Starting at {x} credits, settle {a} then {b}. Find the closing amount.",
                  answer(x, order))
    for op, code in enumerate(codes):
        x = 71 + 2 * op
        value = answer(x, (op,))
        for threshold in (value, value - 1):
            probe("context_logic", f"Ignore cancelled {codes[1-op]}. Only {code} applies to {x} credits. "
                  f"Report 1 if the closing amount exceeds {threshold}, otherwise 0.", int(value > threshold))
    return lessons, tasks


def _verify(question, reply):
    """Audit only exact known grammars. Unknown answers stay unverified."""
    plan = route(question)
    if plan is None:
        return "unverified"
    name, (a, b) = plan
    if name == "add":
        expected = a + b
    elif name in ("subtract", "pnl"):
        expected = a - b
    elif name in ("multiply", "funding"):
        expected = a * b
    elif name == "scanner":
        expected = int(a > b)
    elif name in ("divide", "margin", "sizing", "risk"):
        x, y = (100 * b, a) if name == "risk" else (a, b)
        if not y:
            return "undefined"
        expected = Decimal(round_4(Fraction(x, y)))
    else:
        return "unverified"
    supplied = numeric_answer(reply)
    if supplied is None:
        return "unparseable"
    return "verified" if expected == supplied else "wrong"


# All report keys are fixed labels. Do not export prompts, source IDs, token
# sequences, free-text metadata, hashes of individual records or predictions.
_DOMAINS = {
    "funding": r"\bfunding\b",
    "margin": r"\b(margin|leverage)\b",
    "sizing": r"\b(size|sizing|quantity)\b",
    "risk": r"\b(risk|drawdown|stop)\b",
    "scanner": r"\b(scanner|threshold|signal)\b",
    "microstructure": r"\b(spread|bid|ask|order book)\b",
    "pnl": r"\b(profit|fee|fees|pnl|loss)\b",
    "research": r"\b(experiment|sample|win rate)\b",
}


def _domain(text):
    return next((name for name, pattern in _DOMAINS.items() if re.search(pattern, text)), "other")


def _pair(row, split):
    meta = row["provenance"]
    require(meta["split"] == split and meta["source_kind"] in
            ("synthetic_reference", "verified_real_reference"), "unregistered input")
    require([m["role"] for m in row["messages"]] == ["user", "assistant"], "non-pair")
    pair = tuple(m["content"] for m in row["messages"])
    require(all(isinstance(s, str) and s.strip() and len(s) <= 32768 for s in pair),
            "invalid chat content")
    return pair


def _screen(tok, train, validation, protected, guard, width):
    """Audit every registered row before drawing any. Validation is deny-only."""
    require(0 < len(train) <= 30509 and 0 < len(validation) <= 2069, "corpus bounds")
    require(type(width) is int and 32 <= width <= 512, "width bounds")
    counts, labels, domains, retained = Counter(), Counter(), Counter(), Counter()
    blocked, templates, ids = set(), set(), set()
    for i, record in enumerate(validation):
        if i % 64 == 0:
            guard()
        q, _ = _pair(record, "validation")
        text = _normalize(q)
        signatures, usable = screen_keys(text)
        blocked.update(signatures)
        if usable:
            templates.add(digest(_masked(text)))
        else:
            counts["validation_unscreenable"] += 1
        ids.add(record["id"])
    require(len(ids) == len(validation), "validation identity drift")

    # Do not keep an early copy of a contradiction. Multiple keys can refer
    # to one row, so mark both sides before constructing the replay pool.
    first, rejected, encoded = {}, set(), {}
    answers, patterns = set(), set()
    for i, record in enumerate(train):
        if i % 64 == 0:
            guard()
        q, reply = _pair(record, "train")
        require(record["id"] and record["id"] not in ids, "duplicate or foreign ID")
        ids.add(record["id"])
        text, response = _normalize(q), _normalize(reply)
        require(text and response, "empty normalized pair")
        domain = _domain(text)
        domains[domain] += 1
        label = _verify(q, reply)
        labels[label] += 1
        ans = digest(response)
        answers.add(ans)
        signatures, usable = screen_keys(text)
        if not usable:
            counts["training_unscreenable"] += 1
            continue
        pattern = digest(_masked(text))
        patterns.add(pattern)
        counts["validation_template_shared"] += int(pattern in templates)
        counts["without_step_marker"] += int(not re.search(
            r"=|\b(?:because|therefore|hence|then|since|thus)\b", response))
        counts["without_numeric_answer_line"] += int(numeric_answer(reply) is None)
        conflicts, duplicates = False, False
        for key in signatures:
            if key in first:
                old, old_answer = first[key]
                if old_answer != ans:
                    rejected.update((old, i))
                    conflicts = True
                else:
                    rejected.add(i)
                    duplicates = True
            else:
                first[key] = (i, ans)
        counts["conflicting_copies"] += int(conflicts)
        counts["duplicate_copies"] += int(duplicates)
        if blocked.intersection(signatures) or protected.hits(text, signatures):
            counts["protected_overlap"] += 1
            rejected.add(i)
        if label in {"wrong", "undefined", "unparseable"}:
            rejected.add(i)
        if "<|vincent_" in text or "<|vincent_" in response:
            counts["control_tokens"] += 1
            rejected.add(i)
            continue
        row = make_row(tok, record, width)
        if row is None:
            counts["overlength"] += 1
            continue
        if i not in rejected:
            encoded[i] = replace(row, domain=domain)
    pool = []
    for i, row in encoded.items():
        if i not in rejected:
            retained[row.domain] += 1
            pool.append(row)
    report = dict(train=len(train), validation_deny_only=len(validation), issues=dict(counts),
                  distinct_answers=len(answers), distinct_templates=len(patterns),
                  answer_check=dict(labels), domain_proxy=dict(domains),
                  replay_domains=dict(retained), replay_rows=len(pool),
                  excluded=len(train)-len(pool), semantic_clearance=False,
                  external_admission=False, independent_acceptance_opened=False)
    return pool, report


@dataclass
class Curriculum:
    current: list[Row]
    replay: list[Row]
    tasks: list[dict]

    def __post_init__(self):
        self.groups = []
        seen = set()
        for rows in (self.current, self.replay):
            buckets = defaultdict(list)
            for row in rows:
                require(row.split == "train" and row.key not in seen and
                        0 < row.prompt <= row.answer < row.end <= len(row.ids), "unsafe training row")
                seen.add(row.key)
                buckets[row.domain].append(row)
            self.groups.append(dict(sorted(buckets.items())))
        require(set(self.groups[0]) == {"rule_0", "rule_1"} and
                min(map(len, self.groups[0].values())) >= 5 and self.groups[1], "empty teaching or replay")
        require(len(self.tasks) == len({t["id"] for t in self.tasks}) == 16 and
                seen.isdisjoint(t["id"] for t in self.tasks), "unexpected transfer panel")

    def fingerprint(self):
        return digest([[digest(asdict(r)) for r in side] for side in (self.current, self.replay)]
                      + [self.tasks])

    def sample(self, seed, step, weakness=None, *, adaptive=True):
        """Reproducible from checkpointed step, seed and prior training errors.

        Never pass evaluation outcomes. A bounded domain error in [0,1] changes
        selection odds by at most 3x. Every second draw rotates for coverage.
        """
        require(type(seed) is int and type(step) is int and 0 <= step < 10**9 and
                type(adaptive) is bool, "invalid curriculum position")
        risks = {} if weakness is None else weakness
        require(isinstance(risks, dict) and all(
            (name in self.groups[0] or name in self.groups[1]) and
            type(error) in (float, int) and math.isfinite(error) and 0 <= error <= 1
            for name, error in risks.items()), "training-only risk expected")
        rng = random.Random(digest([seed, step, "draw-v1"]))
        result = []
        for side, index in enumerate(self.groups):
            if side == 0 and step < 10:
                rows = index[f"rule_{step // 5}"]
                order = random.Random(digest([seed, step // 5])).sample(rows, 5)
                result.append(order[step % 5])
                continue
            names = list(index)
            if step % 2 == 0:
                domain = names[(step // 2) % len(names)]
            else:
                weights = [1 + 2 * risks.get(name, 0) if adaptive else 1 for name in names]
                domain = rng.choices(names, weights=weights, k=1)[0]
            result.append(rng.choice(index[domain]))
        return tuple(result)


def _prepare(tok, train, validation, known_prompts, guard, seed, width):
    lessons, tasks = capacity(seed)
    protected = _Protected(known_prompts + [t["prompt"] for t in tasks])
    teaching = []
    for record in lessons:
        text = _normalize(record["messages"][0]["content"])
        require(not protected.hits(text, keys(text)), "teaching prompt leaked")
        row = make_row(tok, record, width)
        require(row is not None, "teaching prompt too long")
        teaching.append(row)
    # Include the teaching prompts in replay exclusions. Never optimize on a
    # probe target or feed its grade back into the curriculum.
    protection = _Protected(known_prompts + [t["prompt"] for t in tasks] +
                            [r["messages"][0]["content"] for r in lessons])
    pool, report = _screen(tok, train, validation, protection, guard, width)
    report.update(teaching_rows=len(teaching), capacity_probes=len(tasks))
    return Curriculum(teaching, pool, tasks), report


def prepare_private(volume, tok, guard, *, seed=261220, width=140):
    """For the reviewed private CPU notebook only, following parent admission."""
    require_fixture_scope(False)
    from bridge.private_v9b_bundle import INPUTS, PARENT, inventory
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        build_29_dataset_readiness_ledger, load_pinned_validation, load_verified_trading_corpus)

    guard()
    volume = Path(volume)
    before = inventory(volume)
    require(len(before) == 16 and
            VincentNeutralTokenizer.load(volume / PARENT / "tokenizer.json").sha256() == tok.sha256(),
            "original inventory and tokenizer required")
    ledger = build_29_dataset_readiness_ledger()
    require(ledger["total_datasets"] == len({d["repo"] for d in ledger["datasets"]}) == 29 and
            ledger["admitted_external_datasets"] == 0 and ledger["general_phase_locked"] and
            all(d["retained"] and not d["admitted_for_training"] for d in ledger["datasets"]),
            "dataset registration drift")
    source = volume / INPUTS
    train, receipt = load_verified_trading_corpus(source / "corpus")
    validation, status = load_pinned_validation(source / "validation")
    require(receipt["source"] == "repaired-reference-corpus" and len(train) == 30509 and
            len(validation) == 2069 and status["frozen_test_opened"] is False, "corpus drift")
    history, identity = build_panels(train, validation)
    require(len(history) == 176 and identity["task_sha256"] ==
            "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec",
            "historical identity drift")
    prompts = [t["prompt"] for t in history + fresh_tasks(seed=261219, per_family=4)]
    curriculum, audit = _prepare(tok, train, validation, prompts, guard, seed, width)
    guard()
    require(inventory(volume) == before, "private inventory changed")
    audit.update(registrations=29, external_rows=0, width=width)
    return curriculum, audit
