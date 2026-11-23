"""Squared-cost entropic maps with bounded working memory."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import NoConvergence, anderson
from scipy.special import logsumexp


BLOCK = 256
CACHE_ENTRIES = 2_000_000
KERNEL_BYTES = 8 * 1024**3


class SinkhornConvergenceError(RuntimeError):
    """The dual iterates did not balance the empirical marginals."""


@dataclass(frozen=True)
class EntropicFit:
    source: np.ndarray
    target: np.ndarray
    eps: float
    cross: tuple
    self_potential: np.ndarray

    def maps(self, query):
        q = query - self.source.mean(0)
        cross = barycenter(q, self.target, self.eps, self.cross[1])
        centered = query + cross - barycenter(q, self.source, self.eps, self.self_potential)
        return cross, centered


class _Cost:
    def __init__(self, a, b, symmetric=False):
        self.a, self.b = a, b
        self.dense = -(a @ b.T) if len(a) * len(b) <= CACHE_ENTRIES else None
        self.symmetric = symmetric

    def kernel(self, f, g, eps):
        kernel = np.empty((len(f), len(g)))
        for start in range(0, len(f), BLOCK):
            sl = slice(start, start + BLOCK)
            cost = -(self.a[sl] @ self.b.T) if self.dense is None else self.dense[sl]
            kernel[sl] = np.exp((f[sl, None] + g - cost) / eps - np.log(len(g)))
        return kernel

    def update(self, dual, eps, reverse=False):
        a, b = (self.b, self.a) if reverse else (self.a, self.b)
        if self.dense is not None:
            cost = self.dense.T if reverse and not self.symmetric else self.dense
            return eps * (np.log(len(b)) - logsumexp((dual - cost) / eps, axis=1))
        out = np.empty(len(a))
        for start in range(0, len(a), BLOCK):
            sl = slice(start, start + BLOCK)
            cost = -(a[sl] @ b.T)
            out[sl] = eps * (np.log(len(b)) - logsumexp((dual - cost) / eps, axis=1))
        return out


class SinkhornMap:
    """Fit the cross and source-self problems with uniform empirical weights."""

    def __init__(self, source, target, *, max_iter=2000, tol=1e-3, kernel_bytes=64 * 1024**2):
        self.source, self.target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
        # Squared cost differs from the centered negative dot product by row and column terms.
        x = self.source - self.source.mean(0)
        self.cross = _Cost(x, self.target - self.target.mean(0))
        self.self_cost = _Cost(x, x, symmetric=True)
        self.cross_scale = float(np.linalg.norm(np.ptp(x, axis=0))
                                 * np.linalg.norm(np.ptp(self.cross.b, axis=0)) / 4)
        if max_iter < 1 or tol <= 0 or kernel_bytes < 0:
            raise ValueError("require positive iterations and tolerance and nonnegative kernel memory")
        self.max_iter, self.tol, self.kernel_bytes = max_iter, tol, kernel_bytes

    def _cross_potential(self, g, eps):
        def residual(p):
            f = self.cross.update(p, eps)
            return (self.cross.update(f, eps, reverse=True) - p) / eps

        # Use a recentered kernel for fast updates when it fits. A log-domain update
        # restores any entries lost to underflow as the scaling factors change.
        if 8 * len(self.source) * len(self.target) <= self.kernel_bytes:
            for _ in range(4):
                f = self.cross.update(g, eps)
                next_g = self.cross.update(f, eps, reverse=True)
                if np.max(np.abs(next_g - g)) / eps <= self.tol:
                    return f, g
                g = next_g
                kernel = self.cross.kernel(f, g, eps)
                v = np.ones(len(g))
                with np.errstate(divide="ignore", invalid="ignore"):
                    for _ in range(min(100, self.max_iter)):
                        u = 1 / (kernel @ v)
                        next_v = (len(g) / len(f)) / (kernel.T @ u)
                        if not np.all(np.isfinite(next_v)) or next_v.min() < 1e-12 or next_v.max() > 1e12:
                            break
                        error = np.max(np.abs(np.log(next_v / v)))
                        v = next_v
                        if error <= self.tol / 2:
                            break
                del kernel
                g = g + eps * np.log(v)
                if np.max(np.abs(residual(g))) <= self.tol:
                    return self.cross.update(g, eps), g

        # The dual potential is defined up to an additive constant.
        def centered_residual(p):
            mismatch = residual(p)
            return mismatch - mismatch.mean()

        g = g - g[0]
        try:
            g = anderson(centered_residual, g, alpha=eps, M=5, maxiter=min(150, self.max_iter),
                         f_tol=self.tol / 2)
        except NoConvergence as err:
            candidate = err.args[0]
            if np.all(np.isfinite(candidate)) and np.max(np.abs(residual(candidate))) < np.max(np.abs(residual(g))):
                g = candidate
        for _ in range(self.max_iter):
            mismatch = residual(g)
            error = np.max(np.abs(mismatch))
            if error <= self.tol:
                return self.cross.update(g, eps), g
            g += eps * mismatch
        raise SinkhornConvergenceError(f"cross fit at eps={eps:.6g}: log marginal error {error:.3g}")

    def fit(self, eps, warm=None):
        """Return both maps at eps in units of half squared distance.

        The tolerance is a maximum absolute log ratio of fitted to requested marginal weights.
        """
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        g = np.zeros(len(self.target)) if warm is None else warm.cross[1]
        self_g = np.zeros(len(self.source)) if warm is None else warm.self_potential

        start = self.cross_scale if warm is None else warm.eps / 3
        stages = []
        temperature = eps * 3
        while temperature < start:
            stages.append(temperature)
            temperature *= 3
        if stages:
            for temperature in reversed([*stages, temperature]):
                _, g = self._cross_potential(g, temperature)
        f, g = self._cross_potential(g, eps)

        if 8 * len(self.source)**2 <= self.kernel_bytes:
            self_g = (self_g + self.self_cost.update(self_g, eps)) / 2
            kernel = self.self_cost.kernel(self_g, self_g, eps)
            u = np.ones(len(self_g))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                for _ in range(min(100, self.max_iter)):
                    scale = kernel @ u
                    next_u = np.sqrt(u / scale)
                    if not np.all(np.isfinite(next_u)) or next_u.min() < 1e-12 or next_u.max() > 1e12:
                        break
                    error = np.max(np.abs(np.log(u * scale)))
                    u = next_u
                    if error <= self.tol / 2:
                        break
            del kernel
            self_g = self_g + eps * np.log(u)
        for _ in range(self.max_iter):
            update = self.self_cost.update(self_g, eps)
            error = np.max(np.abs(update - self_g)) / eps
            if error <= self.tol:
                break
            self_g = (self_g + update) / 2
        else:
            raise SinkhornConvergenceError(f"self fit at eps={eps:.6g}: log marginal error {error:.3g}")
        return EntropicFit(self.source, self.target, eps, (f, g), self_g)


def barycenter(query, support, eps, potential):
    """Evaluate a barycentric map in query blocks."""
    pred = np.empty((len(query), support.shape[1]))
    centered_support = support - support.mean(0)
    for start in range(0, len(query), BLOCK):
        sl = slice(start, start + BLOCK)
        logits = (query[sl] @ centered_support.T + potential) / eps
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        pred[sl] = weights @ support
    return pred
