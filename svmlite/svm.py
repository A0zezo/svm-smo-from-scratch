"""A linear support vector machine trained with the simplified SMO algorithm.

SMO breaks the quadratic programme into the smallest possible sub-problem: two Lagrange multipliers at a
time, chosen heuristically (the second at random here, which is the "simplified" variant), with the pair
clipped to the box and the linear constraint. The gram matrix is precomputed, so a pass costs O(m^2) dot
products and the inner loop reads them instead of recomputing.
"""
from __future__ import annotations

import random


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _prepare(X, y):
    rows = [list(map(float, row)) for row in X]
    labels = [int(value) for value in y]
    if not rows:
        raise ValueError("no training rows")
    if len(rows) != len(labels):
        raise ValueError("X and y must have the same length")
    width = len(rows[0])
    if width == 0:
        raise ValueError("rows are empty")
    if any(len(row) != width for row in rows):
        raise ValueError("all rows must have the same length")
    if any(label not in (-1, 1) for label in labels):
        raise ValueError("labels must be -1 or 1")
    return rows, labels


def _decision(index, alphas, labels, gram, bias, rows=None, point=None):
    if point is None:
        return bias + sum(alphas[k] * labels[k] * gram[index][k] for k in range(len(alphas)))
    return bias + sum(alphas[k] * labels[k] * _dot(rows[k], point) for k in range(len(alphas)))


def train(X, y, C: float = 1.0, tolerance: float = 1e-3, max_passes: int = 5, max_iterations: int = 200, seed: int = 0):
    rows, labels = _prepare(X, y)
    if C <= 0:
        raise ValueError("C must be positive")
    if max_passes < 1:
        raise ValueError("max_passes must be at least 1")
    count = len(rows)
    gram = [[_dot(rows[i], rows[j]) for j in range(count)] for i in range(count)]
    alphas = [0.0] * count
    bias = 0.0
    rng = random.Random(seed)
    passes = 0
    iterations = 0
    while passes < max_passes and iterations < max_iterations:
        changed = 0
        for i in range(count):
            error_i = _decision(i, alphas, labels, gram, bias) - labels[i]
            if not ((labels[i] * error_i < -tolerance and alphas[i] < C) or (labels[i] * error_i > tolerance and alphas[i] > 0)):
                continue
            j = rng.randrange(count - 1)
            if j >= i:
                j += 1
            error_j = _decision(j, alphas, labels, gram, bias) - labels[j]
            old_i, old_j = alphas[i], alphas[j]
            if labels[i] != labels[j]:
                low = max(0.0, old_j - old_i)
                high = min(C, C + old_j - old_i)
            else:
                low = max(0.0, old_i + old_j - C)
                high = min(C, old_i + old_j)
            if low >= high:
                continue
            curvature = 2 * gram[i][j] - gram[i][i] - gram[j][j]
            if curvature >= 0:
                continue
            alphas[j] = min(high, max(low, old_j - labels[j] * (error_i - error_j) / curvature))
            if abs(alphas[j] - old_j) < 1e-5:
                continue
            alphas[i] = old_i + labels[i] * labels[j] * (old_j - alphas[j])
            bias_1 = bias - error_i - labels[i] * (alphas[i] - old_i) * gram[i][i] - labels[j] * (alphas[j] - old_j) * gram[i][j]
            bias_2 = bias - error_j - labels[i] * (alphas[i] - old_i) * gram[i][j] - labels[j] * (alphas[j] - old_j) * gram[j][j]
            if 0 < alphas[i] < C:
                bias = bias_1
            elif 0 < alphas[j] < C:
                bias = bias_2
            else:
                bias = (bias_1 + bias_2) / 2
            changed += 1
        iterations += 1
        passes = passes + 1 if changed == 0 else 0
    weights = [sum(alphas[i] * labels[i] * rows[i][k] for i in range(count)) for k in range(len(rows[0]))]
    support = [i for i in range(count) if alphas[i] > 1e-8]
    return {
        "weights": weights,
        "bias": bias,
        "alphas": alphas,
        "support_vectors": support,
        "iterations": iterations,
        "C": C,
        "tolerance": tolerance,
    }


def predict(model, X):
    rows = [list(map(float, row)) for row in X]
    if model["weights"] and any(len(row) != len(model["weights"]) for row in rows):
        raise ValueError("rows have the wrong number of features")
    return [1 if _dot(model["weights"], row) + model["bias"] > 0 else -1 for row in rows]


def accuracy(model, X, y) -> float:
    labels = [int(value) for value in y]
    guesses = predict(model, X)
    if len(guesses) != len(labels):
        raise ValueError("X and y must have the same length")
    return sum(1 for guess, actual in zip(guesses, labels) if guess == actual) / len(labels)


def hinge_loss(model, X, y) -> float:
    labels = [int(value) for value in y]
    rows = [list(map(float, row)) for row in X]
    total = 0.0
    for row, label in zip(rows, labels):
        margin = label * (_dot(model["weights"], row) + model["bias"])
        total += max(0.0, 1 - margin)
    return total / len(rows)


def margin_width(model) -> float:
    norm = sum(weight * weight for weight in model["weights"]) ** 0.5
    if norm == 0:
        return float("inf")
    return 2 / norm
