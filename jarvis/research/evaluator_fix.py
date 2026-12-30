"""Research-only deterministic answer evaluation for DRMB experiments.

Separates semantic correctness from output-format compliance. LLM self-checks
are advisory and must never drive persistent memory feedback.
"""
from __future__ import annotations
import ast
import operator
import re
from dataclasses import dataclass
from typing import Literal

AnswerKind = Literal["number", "text", "boolean"]

@dataclass(frozen=True)
class Evaluation:
    semantic_correct: bool
    format_ok: bool
    extracted_answer: str | None
    expected_answer: str
    reason: str

_FINAL = re.compile(r"(?im)^\\s*FINAL\\s*:\\s*(.*?)\\s*$")
_NUMERIC_TAIL = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][-+]?\\d+)?)"
    r"\\s*(?:km|m|cm|mm|hours?|minutes?|seconds?|square\\s+units?)?\\s*[.!]?$",
    re.IGNORECASE,
)
_ALLOWED_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                   ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
                   ast.Mod: operator.mod, ast.Pow: operator.pow}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _safe_numeric_expression(value: str) -> float | int | None:
    value = value.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(value, mode="eval")
    except (SyntaxError, ValueError):
        return None
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)
            if abs(float(left)) > 10**12 or abs(float(right)) > 10**9:
                raise ValueError("numeric bound")
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        raise ValueError("unsupported expression")
    try:
        result = visit(tree)
        return result if isinstance(result, (int, float)) and abs(float(result)) <= 10**12 else None
    except (ArithmeticError, ValueError, OverflowError):
        return None

def _extract(raw: str) -> tuple[str | None, bool]:
    matches = _FINAL.findall(raw)
    if matches:
        return matches[-1].strip(), True
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return (lines[-1] if lines else None), False

def evaluate(raw: str, expected: str, kind: AnswerKind) -> Evaluation:
    candidate, format_ok = _extract(raw)
    if candidate is None:
        return Evaluation(False, False, None, str(expected), "empty output")
    if kind == "boolean":
        token = candidate.strip().strip("\"'").lower().rstrip(".")
        correct = token == str(expected).strip().lower()
        return Evaluation(correct, format_ok, token, str(expected), "boolean exact match")
    if kind == "text":
        token = candidate.strip().strip("\"'").strip().rstrip(".").casefold()
        gold = str(expected).strip().strip("\"'").strip().rstrip(".").casefold()
        return Evaluation(token == gold, format_ok, token, str(expected), "text exact match")
    expression = _safe_numeric_expression(candidate)
    if expression is None:
        tail = _NUMERIC_TAIL.search(candidate)
        if tail:
            expression = _safe_numeric_expression(tail.group(1))
    gold = _safe_numeric_expression(str(expected))
    if expression is None or gold is None:
        return Evaluation(False, format_ok, None, str(expected), "numeric answer not safely parseable")
    correct = abs(float(expression) - float(gold)) <= 1e-9
    return Evaluation(correct, format_ok, str(expression), str(expected), "numeric value comparison")

def feedback_eligible(result: Evaluation, *, independent_verifier: bool) -> bool:
    return bool(independent_verifier and result.semantic_correct)
