"""Score calibration fitted on validation data only (temperature, Platt, isotonic). numpy only, fp64."""

from __future__ import annotations

import math

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.clip(z, -60, 60))), np.exp(np.clip(z, -60, 60)) /
                    (1 + np.exp(np.clip(z, -60, 60))))


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray, lo: float = -3.0, hi: float = 3.0) -> float:
    """T minimising NLL of sigmoid(logit / T); golden-section search on log T."""
    logits, labels = np.asarray(logits, float), np.asarray(labels, float)
    if len(logits) < 10 or labels.min() == labels.max():
        return 1.0
    f = lambda lt: _nll(sigmoid(logits / math.exp(lt)), labels)
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return float(math.exp((a + b) / 2))


def fit_platt(scores: np.ndarray, labels: np.ndarray, iters: int = 50, l2: float = 1e-6) -> tuple[float, float]:
    """Logistic regression p = sigmoid(a * s + b) by Newton-Raphson (IRLS)."""
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    if len(s) < 3 or y.min() == y.max():
        return 1.0, 0.0
    w = np.zeros(2)
    x = np.stack([s, np.ones_like(s)], 1)
    for _ in range(iters):
        p = sigmoid(x @ w)
        grad = x.T @ (p - y) + l2 * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(2)
        step = np.linalg.solve(hess + 1e-9 * np.eye(2), grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators. Returns (x thresholds, fitted values) for np.interp-style step application."""
    order = np.argsort(scores, kind="stable")
    x, y = np.asarray(scores, float)[order], np.asarray(labels, float)[order]
    vals, wts, xs = [], [], []
    for xi, yi in zip(x, y):
        vals.append(yi)
        wts.append(1.0)
        xs.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]
            vals[-2:], wts[-2:] = [v], [w]
            xs.pop()
    return np.asarray(xs), np.asarray(vals)


class Calibrator:
    """Monotone map from raw peak logits to probabilities. method: none | temperature | platt | isotonic."""

    def __init__(self, method: str = "temperature") -> None:
        self.method, self.params = method, {}

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> Calibrator:
        if self.method == "temperature":
            self.params = {"T": fit_temperature(logits, labels)}
        elif self.method == "platt":
            a, b = fit_platt(logits, labels)
            self.params = {"a": a, "b": b}
        elif self.method == "isotonic":
            xs, vs = fit_isotonic(logits, labels)
            self.params = {"x": xs.tolist(), "v": vs.tolist()}
        return self

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, float)
        if self.method == "temperature":
            return sigmoid(z / self.params.get("T", 1.0))
        if self.method == "platt":
            return sigmoid(self.params["a"] * z + self.params["b"])
        if self.method == "isotonic":
            xs, vs = np.asarray(self.params["x"]), np.asarray(self.params["v"])
            if len(xs) == 0:
                return sigmoid(z)
            idx = np.clip(np.searchsorted(xs, z, side="right") - 1, 0, len(vs) - 1)
            return vs[idx]
        return sigmoid(z)

    def to_dict(self) -> dict:
        return {"method": self.method, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> Calibrator:
        c = cls(d["method"])
        c.params = d["params"]
        return c
