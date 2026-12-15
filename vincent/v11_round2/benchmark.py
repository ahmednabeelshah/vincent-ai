"""Programmatic, family-disjoint fixtures for engineering validation.

Public prompts cross the model boundary. Specs, family IDs, answer strings and
verification state stay on the evaluator side. No generated corpus is admitted.
"""

import ast
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from itertools import combinations
import json
import math
import random
import re
import unicodedata

DOMAINS = ("mathematics", "reasoning", "coding", "financial")
SPLITS = ("train", "replay", "calibration", "retention", "test_a", "test_b")
OUTPUT = (
    " Reply with the signed integer only.",
    " Reply 1 for true and 0 for false.",
    " Return only a Python arithmetic expression using x, integer constants, +, - and *.",
    " Reply with the amount in cents as an integer only.",
)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str
    family: str
    body: str
    operands: tuple[int, ...]
    gold: str

    @property
    def prompt(self):
        return self.body + OUTPUT[DOMAINS.index(self.domain)]


# Independent vectorized truth tables for the three proposition inputs.
TRUTH_TABLES = (0x88, 0xFD, 0x96, 0xE2, 0x69, 0x7E)


def _item(domain, family, a, b, c):
    if domain == "mathematics":
        body, target = (
            (f"Add {a} and {b}, then subtract {c}.", (a + b) - c),
            (f"Find the product of {a} and {b}, decreased by {c}.", a * b - c),
            (f"Divide {a} by {b} and report the remainder plus {c}.", divmod(a, b)[1] + c),
            (f"What is the distance between {a} and {b}, multiplied by {c}?", abs(a - b) * c),
            (f"Compute {c} more than the square of the difference of {a} and {b}.", (a - b)**2 + c),
            (f"Give the greatest common divisor of {a} and {b}, scaled by {c}.", math.gcd(a, b) * c),
        )[family]
    elif domain == "reasoning":
        # Only propositional operands appear in the prompt.
        x, y, z = a % 2 == 0, b % 3 == 0, c % 5 == 0
        expr, result = (
            ("P and Q", x and y),
            ("(not P or Q) or R", (not x or y) or z),
            ("(P xor Q) xor R", (x != y) != z),
            ("if Q then R else P", z if y else x),
            ("P equals (Q xor R)", x == (y != z)),
            ("at least one but fewer than three of P,Q,R", 0 < sum((x, y, z)) < 3),
        )[family]
        body = f"P: {a} is even. Q: {b} is divisible by 3. R: {c} is divisible by 5. Is {expr} true?"
        target = int(result)
    elif domain == "coding":
        body, target = (
            (f"Scale input x by {a} and add {b}.", f"{a}*x+{b}"),
            (f"Square x after shifting it upward by {a}.", f"(x+{a})*(x+{a})"),
            (f"Multiply both offsets: lower x by {a} in one factor and raise it by {b} in the other.", f"(x-{a})*(x+{b})"),
            (f"Subtract the cube of x from the constant {a}.", f"{a}-x*x*x"),
            (f"Add together {a} times x squared and {b} times x.", f"{a}*x*x+{b}*x"),
            (f"Remove the square of x from {a} copies of x, then decrease by {b}.", f"{a}*x-x*x-{b}"),
        )[family]
        c = 0
        if family in (1, 3):
            b = 0
    else:
        body, amount = (
            (f"Buy {a} units at {b} cents each and pay a flat fee of {c} cents.", Decimal(b) * a + c),
            (f"Receive {a} dollars and {b} cents, then deduct a {c}-cent service fee.", Decimal(a).scaleb(2) + b - c),
            (f"Receive {a} dollars a month for {b} months, plus a {c}-cent credit.", Decimal(a * b).scaleb(2) + c),
            (f"Credit {a} percent simple interest on {b} dollars for {c} years. Give interest only.", Decimal(a) / 100 * b * 100 * c),
            (f"Sell {a} units for {b} cents each after paying {c} cents per unit. Give total profit.", Decimal(b - c) * a),
            (f"An item costs {a} dollars. Apply two flat discounts of {b} and {c} cents. Give the bill.", Decimal(a * 100) - b - c),
        )[family]
        target = int(amount)
    operands = (a, b, c)
    return Task(digest([domain, family, operands])[:24], domain, f"{domain}/{family}", body, operands, str(target))


def _expected(task):
    a, b, c = task.operands
    i = int(task.family.rsplit("/", 1)[1])
    if task.domain == "mathematics":
        gcd_a, gcd_b = a, b
        while gcd_b:
            gcd_a, gcd_b = gcd_b, gcd_a % gcd_b
        return (a - c + b, a * b - c, a - (a // b) * b + c, max(a-b, b-a) * c, a*a - 2*a*b + b*b + c, gcd_a * c)[i]
    if task.domain == "reasoning":
        index = (a % 2 == 0) + 2 * (b % 3 == 0) + 4 * (c % 5 == 0)
        return (TRUTH_TABLES[i] >> index) & 1
    if task.domain == "financial":
        return (a*b+c, 100*a-(c-b), 100*a*b+c, a*b*c, a*b-a*c, 100*a-(b+c))[i]
    # Polynomial coefficients in increasing power order.
    return ((b, a), (a*a, 2*a, 1), (-a*b, b-a, 1), (a, 0, 0, -1), (0, b, a), (-b, a, -1))[i]


def _polynomial(source):
    """Walk a bounded arithmetic AST. Candidate text is never executed."""
    expr = ast.parse(source, mode="eval")
    if sum(1 for _ in ast.walk(expr)) > 48:
        raise ValueError("expression node cap")

    def visit(node):
        if isinstance(node, ast.Name) and node.id == "x":
            return {1: 1}
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1_000_000:
            return {0: node.value}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            terms = visit(node.operand)
            return {p: -v for p, v in terms.items()} if isinstance(node.op, ast.USub) else terms
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            raise ValueError("unsupported expression syntax")
        left, right = visit(node.left), visit(node.right)
        terms = Counter()
        if isinstance(node.op, ast.Mult):
            for p, left_value in left.items():
                for q, right_value in right.items():
                    terms[p + q] += left_value * right_value
        else:
            terms.update(left)
            if isinstance(node.op, ast.Sub):
                terms.subtract(right)
            else:
                terms.update(right)
        if any(p > 3 or abs(v) > 10**9 for p, v in terms.items()):
            raise ValueError("polynomial bound")
        return terms

    return {p: v for p, v in visit(expr.body).items() if v}


def verify(task, response):
    if not isinstance(response, str) or not 0 < len(response) <= 128 or not response.isascii():
        return False
    source = response.strip(" \t\r\n")
    if not source or not source.isprintable() or "#" in source:
        return False
    expected = _expected(task)
    if task.domain == "coding":
        try:
            return _polynomial(source) == {p: v for p, v in enumerate(expected) if v}
        except (SyntaxError, ValueError, RecursionError):
            return False
    pattern = r"[01]" if task.domain == "reasoning" else r"-?(?:0|[1-9][0-9]{0,11})"
    return bool(re.fullmatch(pattern, source)) and int(source) == expected


def _normalize(text):
    return " ".join(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold()))


def _structure(text):
    return re.sub(r"\b\d+\b", "N", _normalize(text))


def audit_splits(splits):
    """Check visible prompts and trusted family metadata across split boundaries."""
    forms = {}
    exact = set()
    ids = set()
    for split, items in splits.items():
        forms[split] = {}
        for item in items:
            norm = _normalize(item.prompt)
            if norm in exact or item.task_id in ids:
                raise ValueError("exact prompt or task contamination")
            exact.add(norm)
            ids.add(item.task_id)
            structural = _structure(item.body)
            tokens = structural.split()
            shingles = frozenset(zip(tokens, tokens[1:], tokens[2:]))
            forms[split][(item.domain, item.family, structural)] = shingles

    maximum = 0.0
    for left, right in combinations(forms.values(), 2):
        for (domain, family, pattern), a in left.items():
            for (other_domain, other_family, other_pattern), b in right.items():
                if family == other_family or pattern == other_pattern:
                    raise ValueError("structural family contamination")
                if domain == other_domain and a and b:
                    similarity = len(a & b) / len(a | b)
                    if similarity >= .85:
                        raise ValueError("near-duplicate prompt contamination")
                    maximum = max(maximum, similarity)
    return {"exact_and_structural_clean": True, "max_within_domain_shingle_jaccard": maximum,
            "semantic_scope": "normalized lexical proxy and known generator families"}


def build_panel(seed, *, per_domain=32):
    if type(seed) is not int or not 0 <= seed <= 63 or not 4 <= per_domain <= 128:
        raise ValueError("invalid panel bounds")
    panel = {}
    for family, split in enumerate(SPLITS):
        rows = []
        for domain in DOMAINS:
            rng = random.Random(int(digest(["vincent-round2-v1", seed, split, domain]), 16))
            seen = set()
            max_items = per_domain if split in ("test_a", "test_b") else max(4, per_domain // 2)
            for _ in range(max_items * 30):
                if len(seen) == max_items:
                    break
                a, b, c = (rng.randrange(2, 401) for _ in range(3))
                a += seed * 401
                if domain == "reasoning":
                    # Stratify Boolean inputs before sampling nuisance magnitudes.
                    truth = len(seen) % 8
                    a = 2 * a + (0 if truth & 1 else 1)
                    b = 3 * b + (0 if truth & 2 else 1)
                    c = 5 * c + (0 if truth & 4 else 1)
                row = _item(domain, family, a, b, c)
                if row.task_id not in seen:
                    if not verify(row, row.gold):
                        raise ValueError(f"independent oracle disagrees on {row.family}")
                    seen.add(row.task_id)
                    rows.append(row)
            if len(seen) != max_items:
                raise ValueError("panel generation exhausted")
        panel[split] = tuple(rows)
    audit_splits(panel)
    return panel


def baseline_predictions(train, tests, seed):
    """Training-label random draw, majority, prompt-rule and supervised 1-NN."""
    by_domain = {d: [row for row in train if row.domain == d] for d in DOMAINS}
    counts = {d: Counter(row.gold for row in rows) for d, rows in by_domain.items()}
    vectors = {d: [(row.gold, Counter(_normalize(row.body).split())) for row in rows]
               for d, rows in by_domain.items()}
    rng = random.Random(seed)
    output = {name: [] for name in ("random", "majority", "heuristic", "supervised_1nn")}
    for task in tests:
        d = task.domain
        random_response = str(rng.randrange(2)) if d == "reasoning" else rng.choice(by_domain[d]).gold
        words = Counter(_normalize(task.body).split())
        nums = [int(x) for x in re.findall(r"\d+", task.body)]
        if d == "reasoning":
            heuristic = str(int(nums[0] % 2 == 0))
        elif d == "coding":
            heuristic = f"x+{nums[0]}"
        else:
            heuristic = str(sum(nums))
        nearest = max(vectors[d], key=lambda item: sum((words & item[1]).values())
                      / sum((words | item[1]).values()))[0]
        for name, response in zip(output, (random_response, counts[d].most_common(1)[0][0], heuristic, nearest)):
            output[name].append(verify(task, response))
    return output
