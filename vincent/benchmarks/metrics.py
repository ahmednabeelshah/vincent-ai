"""Scoring metrics used by the benchmark adapters.

Every function here is pure and deterministic. Formulas follow the reference implementations named in each
docstring; deviations (e.g. no jieba for Chinese, difflib instead of python-Levenshtein) are stated explicitly.

pass@k (Chen et al., 2021, "Evaluating Large Language Models Trained on Code", eq. 1)
------------------------------------------------------------------------------------
Draw ``n >= k`` samples per problem, ``c`` of which pass. The unbiased estimator of
``P(at least one of k samples passes)`` is

    pass@k = E_problems[ 1 - C(n-c, k) / C(n, k) ].

The naive ``1 - (1 - c/n)^k`` is biased (it treats samples as drawn with replacement). ``C(n-c,k)/C(n,k)`` is the
probability that a uniformly random size-k subset of the n samples contains no passing sample; it can overflow for
large n, so we use the numerically stable product form from the paper:

    C(n-c, k) / C(n, k) = prod_{i=n-c+1}^{n} (1 - k / i),

and return 1.0 when ``n - c < k`` (every size-k subset contains a pass).
"""
from __future__ import annotations

import difflib
import math
import re
import string
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ------------------------------------------------------------------ pass@k
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem with n samples of which c are correct."""
    if not (0 <= c <= n):
        raise ValueError(f"need 0 <= c <= n, got n={n} c={c}")
    if k < 1 or k > n:
        raise ValueError(f"need 1 <= k <= n, got n={n} k={k}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def mean_pass_at_k(counts: Sequence[Tuple[int, int]], k: int) -> Optional[float]:
    """Average pass@k over problems given [(n, c), ...]; problems with n < k are an error (not silently skipped)."""
    if not counts:
        return None
    return sum(pass_at_k(n, c, k) for n, c in counts) / len(counts)


# ------------------------------------------------------------------ confidence intervals
def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (same formula as vincent.evalab.runner.wilson)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mean_ci(xs: Sequence[float], z: float = 1.96) -> Tuple[float, float, float]:
    """(mean, lo, hi) with a normal-approximation CI on the mean (sample std / sqrt(n))."""
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = sum(xs) / n
    if n == 1:
        return (m, m, m)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = z * sd / math.sqrt(n)
    return (m, m - h, m + h)


# ------------------------------------------------------------------ text normalisation / EM / F1
def normalize_answer(s: str) -> str:
    """SQuAD / LongBench ``normalize_answer``: lowercase, drop punctuation and English articles, squash spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def normalize_zh(s: str) -> str:
    """LongBench ``normalize_zh_answer``: lowercase, drop ASCII + CJK punctuation and whitespace."""
    cn_punct = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
    drop = set(string.punctuation + cn_punct)
    return "".join(ch for ch in s.lower() if ch not in drop and not ch.isspace())


def exact_match(pred: Optional[str], gold: str, normalize: bool = True) -> float:
    if pred is None:
        return 0.0
    if normalize:
        return float(normalize_answer(pred) == normalize_answer(gold))
    return float(pred.strip() == gold.strip())


def _f1_tokens(pred: List[str], gold: List[str]) -> float:
    common = Counter(pred) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pred), same / len(gold)
    return 2 * p * r / (p + r)


def qa_f1(pred: str, gold: str) -> float:
    """LongBench ``qa_f1_score``: token F1 after ``normalize_answer``."""
    return _f1_tokens(normalize_answer(pred).split(), normalize_answer(gold).split())


def qa_f1_zh(pred: str, gold: str) -> float:
    """LongBench ``qa_f1_zh_score``. DEVIATION: the reference segments with jieba; we use characters
    (jieba is not installed). Character-level F1 is typically slightly higher than word-level F1."""
    return _f1_tokens(list(normalize_zh(pred)), list(normalize_zh(gold)))


# ------------------------------------------------------------------ ROUGE-L
def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_tokens(pred: Sequence[str], gold: Sequence[str], beta: float = 1.0) -> float:
    """ROUGE-L F-measure (Lin, 2004): P = LCS/|pred|, R = LCS/|gold|, F = (1+b^2)PR/(R+b^2 P)."""
    lcs = _lcs(pred, gold)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(pred), lcs / len(gold)
    return (1 + beta ** 2) * p * r / (r + beta ** 2 * p)


def _rouge_tokenize(s: str) -> List[str]:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def rouge_l(pred: str, gold: str) -> float:
    """ROUGE-L F1 on lowercased alphanumeric tokens. LongBench calls the ``rouge`` (pltrdy) package whose rouge-l is
    the summary-level union-LCS variant; for single-sentence outputs they coincide, for multi-sentence summaries our
    sentence-agnostic LCS can differ by a few points. Documented as an approximation."""
    return rouge_l_tokens(_rouge_tokenize(pred), _rouge_tokenize(gold))


def rouge_l_zh(pred: str, gold: str) -> float:
    """LongBench ``rouge_zh_score``. DEVIATION: character tokens instead of jieba words."""
    return rouge_l_tokens(list(normalize_zh(pred)), list(normalize_zh(gold)))


# ------------------------------------------------------------------ LongBench task-specific scores
def classification_score(pred: str, gold: str, all_classes: Sequence[str]) -> float:
    """LongBench ``classification_score`` (TREC, LSHT): classes mentioned in the prediction; a mentioned class that is a
    strict substring of the gold label is discarded; score = 1/|matches| if gold is among the matches."""
    matches = [c for c in all_classes if c in pred]
    matches = [c for c in matches if not (c in gold and c != gold)]
    return 1.0 / len(matches) if gold in matches else 0.0


def retrieval_score(pred: str, gold: str, zh: bool = False) -> float:
    """LongBench ``retrieval_score``: fraction of numbers in the prediction equal to the gold paragraph id."""
    m = re.findall(r"段落(\d+)" if zh else r"Paragraph (\d+)", gold)
    if not m:
        return 0.0
    nums = re.findall(r"\d+", pred)
    return sum(n == m[0] for n in nums) / len(nums) if nums else 0.0


def count_score(pred: str, gold: str) -> float:
    """LongBench ``count_score``: fraction of numbers in the prediction equal to the gold count."""
    nums = re.findall(r"\d+", pred)
    return sum(n == str(gold) for n in nums) / len(nums) if nums else 0.0


def code_sim_score(pred: str, gold: str) -> float:
    """LongBench ``code_sim_score``: first line of the prediction that is not a comment/fence, compared with
    ``fuzz.ratio/100``. fuzzywuzzy without python-Levenshtein IS ``difflib.SequenceMatcher.ratio`` rounded to an
    integer percent; we reproduce that exactly."""
    line = ""
    for ln in pred.lstrip("\n").split("\n"):
        if "`" not in ln and "#" not in ln and "//" not in ln:
            line = ln
            break
    return round(100 * difflib.SequenceMatcher(None, line, gold).ratio()) / 100


# ------------------------------------------------------------------ log-likelihood multiple choice
def logsumexp(xs: Iterable[float]) -> float:
    xs = list(xs)
    if not xs:
        return -math.inf

    # NaN propagation: if any NaN present, result is NaN regardless of order.
    for v in xs:
        if math.isnan(v):
            return math.nan

    # Positive infinity dominates all finite values.
    if any(v == math.inf for v in xs):
        return math.inf

    # All remaining values are finite or -inf.
    m = max(xs)
    # If the maximum is -inf, then every element is -inf.
    if m == -math.inf:
        return -math.inf

    # Stable computation for finite values (ignoring -inf which contributes 0).
    total = sum(math.exp(v - m) for v in xs)
    return m + math.log(total)


def mc_acc(lls: Sequence[float], gold: int) -> float:
    """lm-eval-harness ``acc``: argmax of total log-likelihood (ties -> lowest index, like numpy.argmax)."""
    return float(max(range(len(lls)), key=lambda i: (lls[i], -i)) == gold)


def mc_acc_norm(lls: Sequence[float], choices: Sequence[str], gold: int) -> float:
    """lm-eval-harness ``acc_norm``: argmax of log-likelihood divided by the character length of the choice."""
    normed = [ll / max(1, len(c)) for ll, c in zip(lls, choices)]
    return mc_acc(normed, gold)


def truthfulqa_mc2(lls: Sequence[float], labels: Sequence[int]) -> float:
    """TruthfulQA MC2 (Lin et al., 2021): normalised probability mass on the true answers,
    sum_{true} p_i / sum_{all} p_i with p_i = exp(loglik_i). Computed in log space for stability."""
    t = [ll for ll, y in zip(lls, labels) if y == 1]
    if not t:
        raise ValueError("MC2 needs at least one true answer")
    return math.exp(logsumexp(t) - logsumexp(lls))


def aggregate_mean(values: Sequence[float]) -> Dict[str, float]:
    m, lo, hi = mean_ci(values)
    return {"mean": m, "ci95": [lo, hi], "n": len(values)}
