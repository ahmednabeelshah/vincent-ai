"""Answer extraction rules, transcribed from the reference harnesses named in each docstring.

Extraction is part of the metric: the same model output can score differently under different extractors, so each
adapter uses the rule of the harness whose numbers it intends to reproduce, and reports which one.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

from ..verifiers import extract_boxed, math_equal


# ------------------------------------------------------------------ multiple choice letters
def mmlu_pro_extract(text: str, n_choices: int = 10) -> Optional[str]:
    """TIGER-Lab MMLU-Pro ``evaluate_from_*.py``: ``answer is \\(?([A-J])\\)?``, then ``.*[aA]nswer:\\s*([A-J])``,
    then the last standalone capital letter in range."""
    L = "ABCDEFGHIJ"[:n_choices]
    m = re.search(rf"answer is \(?([{L}])\)?", text)
    if m:
        return m.group(1)
    m = re.search(rf".*[aA]nswer:\s*\(?([{L}])\)?", text)
    if m:
        return m.group(1)
    m = re.search(rf"\b([{L}])\b(?!.*\b[{L}]\b)", text, re.DOTALL)
    return m.group(1) if m else None


def simple_evals_mc_extract(text: str, n_choices: int = 4) -> Optional[str]:
    """openai/simple-evals ``ANSWER_PATTERN_MULTICHOICE``: ``(?i)Answer[ \\t]*:[ \\t]*\\$?([A-D])\\$?`` (first match).
    Generalised to n choices; also accepts ``(B)`` and ``**B**``."""
    L = "ABCDEFGHIJ"[:n_choices]
    m = re.search(rf"(?i)Answer[ \t]*:[ \t]*[\*\$\(]*([{L}])[\*\$\)]*(?![A-Za-z])", text)
    return m.group(1).upper() if m else None


def letter_extract(text: str, n_choices: int) -> Optional[str]:
    """Generic generative-MC extractor: simple-evals pattern, then 'answer is (X)', then \\boxed{X}, then a bare
    leading letter, then the last standalone letter."""
    L = "ABCDEFGHIJ"[:n_choices]
    r = simple_evals_mc_extract(text, n_choices)
    if r:
        return r
    m = re.findall(rf"(?i)answer is[ :]*\(?([{L}])\)?(?![A-Za-z])", text)
    if m:
        return m[-1].upper()
    b = extract_boxed(text)
    if b and re.fullmatch(rf"\(?([{L}])\)?", b.strip()):
        return b.strip().strip("()")
    m = re.match(rf"\s*\(?([{L}])\)?(?:[.:)\s]|$)", text)
    if m:
        return m.group(1)
    m = re.search(rf"\b([{L}])\b(?!.*\b[{L}]\b)", text, re.DOTALL)
    return m.group(1) if m else None


# ------------------------------------------------------------------ numbers (GSM8K / AIME)
_NUM = r"-?[$0-9.,]{2,}|-?[0-9]+"


def gsm8k_strict(text: str) -> Optional[str]:
    """lm-eval ``gsm8k`` strict-match filter: ``#### (\\-?[0-9\\.\\,]+)``."""
    m = re.search(r"#### (\-?[0-9\.\,]+)", text)
    return m.group(1) if m else None


def gsm8k_flexible(text: str) -> Optional[str]:
    """Flexible extraction: \\boxed{} > 'The answer is X' > '#### X' > last number (lm-eval flexible-extract)."""
    b = extract_boxed(text)
    if b:
        nums = re.findall(_NUM, b)
        return nums[-1] if nums else b
    for rx in (r"(?i)the (?:final )?answer is[:\s]*\$?\s*(" + _NUM + ")", r"#### (\-?[0-9\.\,]+)"):
        m = re.findall(rx, text)
        if m:
            return m[-1].rstrip(".,")
    nums = re.findall(_NUM, text)
    return nums[-1].rstrip(".,") if nums else None


def normalize_number(s: Optional[str]) -> Optional[Fraction]:
    if s is None:
        return None
    t = s.strip().replace(",", "").replace("$", "").rstrip(".").strip()
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def numbers_equal(pred: Optional[str], gold: str) -> bool:
    a, b = normalize_number(pred), normalize_number(gold)
    return a is not None and b is not None and a == b


def aime_extract(text: str) -> Optional[int]:
    """AIME answers are integers 000-999: last \\boxed{} if present, else the last integer in the text."""
    b = extract_boxed(text)
    src = b if b is not None else text
    m = re.findall(r"-?\d+", src.replace(",", ""))
    if not m:
        return None
    v = int(m[-1])
    return v


# ------------------------------------------------------------------ MATH (Hendrycks et al. 2021 normalisation)
def _fix_fracs(s: str) -> str:
    subs = s.split("\\frac")
    new = subs[0]
    for sub in subs[1:]:
        new += "\\frac"
        if sub[:1] == "{":
            new += sub
            continue
        if len(sub) < 2:
            return s
        a, b = sub[0], sub[1]
        if b != "{":
            new += "{" + a + "}{" + b + "}" + sub[2:]
        else:
            new += "{" + a + "}" + b + sub[2:]
    return new


def _fix_a_slash_b(s: str) -> str:
    parts = s.split("/")
    if len(parts) != 2:
        return s
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return s
    return "\\frac{" + str(a) + "}{" + str(b) + "}" if s == f"{a}/{b}" else s


def _remove_right_units(s: str) -> str:
    if "\\text{ " in s:
        return s.split("\\text{ ")[0]
    return s


def _fix_sqrt(s: str) -> str:
    if "\\sqrt" not in s:
        return s
    parts = s.split("\\sqrt")
    new = parts[0]
    for p in parts[1:]:
        if p[:1] and p[0] != "{":
            new += "\\sqrt{" + p[0] + "}" + p[1:]
        else:
            new += "\\sqrt" + p
    return new


def math_strip_string(s: str) -> str:
    """``strip_string`` from hendrycks/math ``is_equiv`` (MATH-500 / Lightman et al. reuse it)."""
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "")
    s = _remove_right_units(s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if not s:
        return s
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    return _fix_a_slash_b(s)


def math_is_equiv(pred: Optional[str], gold: str) -> bool:
    """Hendrycks ``is_equiv`` (string equality after ``strip_string``); if that fails, fall back to the repo's safe
    numeric/symbolic comparison (``vincent.verifiers.math_equal``: Fractions, then sympy on a whitelisted grammar).
    The fallback can only turn a Hendrycks-false into true for mathematically equal answers (e.g. '1/2' vs '0.50')."""
    if pred is None:
        return False
    a, b = math_strip_string(pred), math_strip_string(gold)
    if a == b:
        return True
    plain = lambda t: re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", t).replace("\\cdot", "*")  # noqa: E731
    return math_equal(plain(a), plain(b)).ok
