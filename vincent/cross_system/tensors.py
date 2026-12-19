"""Dependency-free tensor-shape and linear-algebra compatibility layer.

The source branches speak PyTorch (``Tensor`` shapes ``[rows, features]``,
gate logits ``[rows, banks]``).  This layer speaks the same shape contract
with plain Python sequences so the consolidated validation framework runs on
free GitHub CPU with no installs, and so disabled-feature parity can be
checked bitwise.  Adapters validate shapes instead of silently broadcasting:
incompatible dimensions are a hard error, which is the point of a
compatibility layer.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def shape(matrix: Sequence[Sequence[float]]) -> Tuple[int, int]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    for row in matrix:
        if len(row) != cols:
            raise ValueError("ragged tensor: rows have inconsistent lengths")
        for value in row:
            if not math.isfinite(value):
                raise ValueError("non-finite tensor value rejected (NaN/inf)")
    return rows, cols


def require_shape(
    matrix: Sequence[Sequence[float]], *, rows: int = -1, cols: int = -1, name: str = "tensor"
) -> Tuple[int, int]:
    got_rows, got_cols = shape(matrix)
    if rows >= 0 and got_rows != rows:
        raise ValueError(f"{name}: expected {rows} rows, got {got_rows}")
    if cols >= 0 and got_cols != cols:
        raise ValueError(f"{name}: expected {cols} columns, got {got_cols}")
    return got_rows, got_cols


def copy_matrix(matrix: Sequence[Sequence[float]]) -> Matrix:
    return [[float(v) for v in row] for row in matrix]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dot: dimension mismatch {len(a)} vs {len(b)}")
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = norm(a) * norm(b)
    if denom == 0.0:
        return 0.0
    return dot(a, b) / denom


def softmax(row: Sequence[float]) -> Vector:
    if not row:
        raise ValueError("softmax of empty row")
    peak = max(row)
    exps = [math.exp(v - peak) for v in row]
    total = math.fsum(exps)
    return [v / total for v in exps]


def matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    rows, cols = shape(matrix)
    if cols != len(vector):
        raise ValueError(f"matvec: matrix has {cols} columns, vector has {len(vector)}")
    return [dot(row, vector) for row in matrix]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    a_rows, a_cols = shape(a)
    b_rows, b_cols = shape(b)
    if a_cols != b_rows:
        raise ValueError(f"matmul: inner dimension mismatch {a_cols} vs {b_rows}")
    columns = [[b[r][c] for r in range(b_rows)] for c in range(b_cols)]
    return [[dot(a[r], columns[c]) for c in range(b_cols)] for r in range(a_rows)]


def solve_linear(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> Vector:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n, cols = shape(matrix)
    if n != cols or len(rhs) != n:
        raise ValueError("solve_linear requires a square system")
    aug = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("singular system in solve_linear")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col] / pivot_value
            if factor != 0.0:
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] / aug[i][i] for i in range(n)]


class AlignmentBridge:
    """Frozen ridge-fitted representation bridge (Codex AlignmentBridge).

    Shape ``[source_features, target_features]``.  It is a separate
    experiment artifact, never parent checkpoint state, and its coefficients
    count as overhead even though they are not trainable.
    """

    def __init__(self, matrix: Matrix, bias: Vector):
        rows, cols = shape(matrix)
        if len(bias) != cols:
            raise ValueError("alignment bias length must equal target features")
        self.matrix = copy_matrix(matrix)
        self.bias = [float(v) for v in bias]
        self.source_features = rows
        self.target_features = cols

    def coefficient_count(self) -> int:
        return self.source_features * self.target_features + self.target_features

    def apply(self, hidden: Sequence[Sequence[float]], *, strength: float = 1.0) -> Matrix:
        require_shape(hidden, cols=self.source_features, name="alignment input")
        out: Matrix = []
        for row in hidden:
            projected = [
                self.bias[c]
                + math.fsum(row[r] * self.matrix[r][c] for r in range(self.source_features))
                for c in range(self.target_features)
            ]
            if strength == 1.0 or self.source_features != self.target_features:
                out.append(projected)
            else:
                out.append(
                    [row[i] + strength * (projected[i] - row[i]) for i in range(len(row))]
                )
        return out


def fit_ridge_alignment(
    source: Sequence[Sequence[float]],
    target: Sequence[Sequence[float]],
    *,
    ridge: float = 0.001,
) -> AlignmentBridge:
    """Fit ``target ~= source @ W + b`` on paired anchor rows.

    Mirrors Codex ``fit_ridge_alignment``: fit only on development-train
    anchors; the caller is responsible for that provenance, and the config
    layer refuses to enable alignment with zero anchors.
    """
    rows, source_dim = shape(source)
    target_rows, target_dim = shape(target)
    if rows != target_rows or rows == 0:
        raise ValueError("alignment anchors must be paired and non-empty")
    if ridge < 0:
        raise ValueError("ridge must be >= 0")
    # Normal equations on [source | 1].
    dim = source_dim + 1
    gram = [[0.0] * dim for _ in range(dim)]
    rhs = [[0.0] * target_dim for _ in range(dim)]
    for i in range(rows):
        x = list(source[i]) + [1.0]
        for a in range(dim):
            for b in range(dim):
                gram[a][b] += x[a] * x[b]
            for c in range(target_dim):
                rhs[a][c] += x[a] * target[i][c]
    for a in range(source_dim):  # do not regularise the bias term
        gram[a][a] += ridge
    weights = [
        solve_linear(gram, [rhs[a][c] for a in range(dim)]) for c in range(target_dim)
    ]
    matrix = [[weights[c][r] for c in range(target_dim)] for r in range(source_dim)]
    bias = [weights[c][source_dim] for c in range(target_dim)]
    return AlignmentBridge(matrix, bias)


def alignment_error(
    bridge: AlignmentBridge,
    source: Sequence[Sequence[float]],
    target: Sequence[Sequence[float]],
) -> float:
    projected = bridge.apply(source)
    require_shape(target, rows=len(projected), cols=bridge.target_features, name="target")
    total = 0.0
    count = 0
    for p_row, t_row in zip(projected, target):
        for p, t in zip(p_row, t_row):
            total += (p - t) ** 2
            count += 1
    return total / count if count else 0.0
