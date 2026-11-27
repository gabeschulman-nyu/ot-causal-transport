"""Changes-in-changes across groups: predict a held-out group's treated outcomes from its controls.

Potential outcomes follow Y(t) = h_t(V, U), with V a group-level covariate, Law(U | group) free to vary across
groups, and h_t shared by all groups. If h_0(v, .) is invertible and h_0, h_1 are cyclically comonotone, the map
k_v = h_1(v, .) o h_0(v, .)^{-1} is the Brenier (squared-cost OT) map from the controls to the treated given V, in
every group (Torous, Gunsilius and Rigollet, J. Causal Inference 2024, Thm 2, with treatment arm in the role of the
period). The map is learned in the source groups and applied to the held-out group's controls.

Each estimator takes a Ctx (source controls Sc, source treated St, target controls Tc) and returns predicted Y(1)
draws for the target, one per target control, shape (m, d). The neural estimator is in monge_gap.py.
"""
from __future__ import annotations

import numpy as np
import ot
import pandas as pd
from sklearn.linear_model import LinearRegression


class Ctx:
    """Shared standardization: outcomes by the source sd (or left in their units with standardize=False, as in
    Torous et al.), covariates by source mean and sd."""

    def __init__(self, Sc, St, Tc, ycols, wcols, seed=0, standardize=True):
        self.ycols, self.wcols = ycols, wcols
        S = pd.concat([Sc, St])
        self.ysd = S[ycols].std().to_numpy() if standardize else np.ones(len(ycols))
        self.wm, self.ws = S[wcols].mean(), S[wcols].std().replace(0, 1)
        self.Sc, self.St, self.Tc = Sc, St, Tc
        self.rng = np.random.default_rng(seed)

    def y(self, D):
        return D[self.ycols].to_numpy() / self.ysd

    def w(self, D):
        return ((D[self.wcols] - self.wm) / self.ws).to_numpy()

    def out(self, Yz):
        return Yz * self.ysd


def exact_plan(A, B):
    """Exact OT plan (squared Euclidean) between uniform samples A and B. POT's default cap of 1e5 network simplex
    iterations stops short of the optimum at a few thousand points; this raises one cap and checks optimality."""
    P, log = ot.emd(np.full(len(A), 1 / len(A)), np.full(len(B), 1 / len(B)), ot.dist(A, B), numItermax=10**9,
                    log=True)
    if log["result_code"] != 1:
        raise RuntimeError(f"exact OT did not reach the optimum: {log['warning']}")
    return P


def _exact_ot_map(A, B):
    """Barycentric projection of the exact OT plan from sample A to sample B; with equal sample sizes the plan is a
    permutation."""
    P = exact_plan(A, B)
    return (P @ B) / P.sum(1, keepdims=True)


def _nn_extend(A, TA, Q):
    """Map new points Q with the image of their nearest neighbour in A (Torous et al., Sec. 3.3)."""
    return TA[ot.dist(Q, A).argmin(1)]


def entropic_potential(A, B, eps, iters=2000, tol=1e-6, device="cpu"):
    """Log-domain Sinkhorn for uniform weights and cost 1/2 |a - b|^2. Returns the dual potential g on B."""
    import torch

    a, b = (torch.as_tensor(X, dtype=torch.float64, device=device) for X in (A, B))
    C = 0.5 * torch.cdist(a, b) ** 2
    la, lb = -np.log(len(A)), -np.log(len(B))
    f, g = torch.zeros(len(A), dtype=C.dtype, device=device), torch.zeros(len(B), dtype=C.dtype, device=device)
    for i in range(iters):
        f = -eps * torch.logsumexp((g[None, :] - C) / eps + lb, dim=1)
        g = -eps * torch.logsumexp((f[:, None] - C) / eps + la, dim=0)
        if i % 20 == 0:  # the g update makes the column marginals exact; check the row marginals
            row = torch.exp((f[:, None] + g[None, :] - C) / eps + la + lb).sum(1)
            if (row * len(A) - 1).abs().max() < tol:
                break
    return g.cpu().numpy()


def entropic_map(B, g, eps, Q, device="cpu"):
    """The entropic OT map of Pooladian and Niles-Weed (2021) at points Q: the barycentric projection of the
    entropic plan, T(x) = sum_j B_j softmax_j((g_j - 1/2 |x - B_j|^2) / eps). Defined at every x."""
    import torch

    q, b = (torch.as_tensor(X, dtype=torch.float64, device=device) for X in (Q, B))
    logits = (torch.as_tensor(g, device=device)[None, :] - 0.5 * torch.cdist(q, b) ** 2) / eps
    return (torch.softmax(logits, dim=1) @ b).cpu().numpy()


def entropic_draws(B, g, eps, Q, rng):
    """One draw per point of Q from the entropic plan's conditional law, P(B_j | x) = softmax_j((g_j - 1/2 |x - B_j|^2)
    / eps), by the Gumbel-max trick. Unlike the barycentric map, the draws can split an atom of Q."""
    import torch

    q, b = torch.as_tensor(Q, dtype=torch.float64), torch.as_tensor(B, dtype=torch.float64)
    logits = (torch.as_tensor(g)[None, :] - 0.5 * torch.cdist(q, b) ** 2) / eps
    gumbel = torch.as_tensor(rng.gumbel(size=logits.shape))
    return B[(logits + gumbel).argmax(1).numpy()]


def naive(c: Ctx):
    """Reference: the source treated outcomes, ignoring the target."""
    return c.out(c.y(c.St)[c.rng.integers(len(c.St), size=len(c.Tc))])


def _location(c: Ctx):
    """Linear location model per arm in W: residuals of both source arms and of the target controls."""
    W0, W1, Wt = c.w(c.Sc), c.w(c.St), c.w(c.Tc)
    m0, m1 = LinearRegression().fit(W0, c.y(c.Sc)), LinearRegression().fit(W1, c.y(c.St))
    r0, r1 = c.y(c.Sc) - m0.predict(W0), c.y(c.St) - m1.predict(W1)
    return r0, r1, c.y(c.Tc) - m0.predict(Wt), m1.predict(Wt)


def additive(c: Ctx):
    """Target controls plus the source difference in arm means given W (linear in W): k(y) = y + tau(w).
    The difference-in-differences analogue."""
    r0, r1, rt, mt = _location(c)
    return c.out(mt + rt)


def ot_map(c: Ctx):
    """Torous et al.'s estimator: the exact OT map between the source arms, extended to the target controls by
    nearest neighbour. Given W, it is applied to the residuals of a linear location model per arm:
    k_w(y) = m_1(w) + T(y - m_0(w))."""
    r0, r1, rt, mt = _location(c)
    return c.out(mt + _nn_extend(r0, _exact_ot_map(r0, r1), rt))


def entropic(c: Ctx, eps: float = 0.1):
    """The entropic OT map between the source arms (Sinkhorn plus barycentric projection), applied to the target
    controls without a nearest-neighbour step; given W, on the residuals of a linear location model per arm.
    eps is in units of the cost 1/2 |y - y'|^2 on outcomes standardized by the source sd."""
    r0, r1, rt, mt = _location(c)
    return c.out(mt + entropic_map(r1, entropic_potential(r0, r1, eps), eps, rt))


def entropic_plan(c: Ctx, eps: float = 0.1):
    """Draws from the entropic plan between the source arms, given each target control; on residuals given W."""
    r0, r1, rt, mt = _location(c)
    return c.out(mt + entropic_draws(r1, entropic_potential(r0, r1, eps), eps, rt, c.rng))


def tensorized_cic(c: Ctx):
    """Athey and Imbens (2006) changes-in-changes applied to each outcome coordinate separately:
    k_j(y) = F_{1,j}^{-1}(F_{0,j}(y_j)). Ignores the dependence between coordinates (Torous et al., Sec. 4)."""
    r0, r1, rt, mt = _location(c)
    out = np.empty_like(rt)
    for j in range(rt.shape[1]):
        u = np.searchsorted(np.sort(r0[:, j]), rt[:, j], side="right") / len(r0)
        out[:, j] = np.quantile(r1[:, j], np.clip(u, 0, 1), method="inverted_cdf")
    return c.out(mt + out)


def discrete_cic_cdfs(p00, p01, p10, tol=1e-12):
    """Changes-in-changes for an outcome on a grid of values (Athey and Imbens 2006, discrete model).

    p00, p01, p10: weights on the same grid for the source group's first and second years and the target's first
    year. Returns three CDFs on the grid for the target's second-year outcome without treatment: the lower bound
    F10(F00^(-1)(F01)), the point identified when U is independent of the group given the outcome (the assumption
    behind breaking ties with uniform noise), and the upper bound F10(F00^-1(F01)), with F^-1(q) the smallest and
    F^(-1)(q) the largest support point of F00 at which F00 >= q and F00 <= q (Theorems 4.1 and 4.2 of NBER t0280;
    4.1 is the bounds result in the Econometrica version). Each CDF puts its mass on the support of p01; target
    mass above the largest source first-year value goes to the top.
    """
    F00, F01, F10 = (np.cumsum(p) / np.sum(p) for p in (p00, p01, p10))
    s00, s01 = np.flatnonzero(np.asarray(p00) > 0), np.flatnonzero(np.asarray(p01) > 0)
    F00[s00[-1]:], F01[s01[-1]:] = 1.0, 1.0
    a, b = F00[s00], F10[s00].copy()
    b[-1] = 1.0
    q = F01[s01]
    upper = b[np.minimum(np.searchsorted(a, q - tol), len(a) - 1)]
    k = np.searchsorted(a, q + tol, side="right") - 1
    lower = np.where(k >= 0, b[np.maximum(k, 0)], 0.0)
    point = np.interp(q, np.r_[0.0, a], np.r_[0.0, b])
    at = np.searchsorted(s01, np.arange(len(F01)), side="right") - 1  # last support point of p01 at or below
    return tuple(np.where(at >= 0, f[np.maximum(at, 0)], 0.0) for f in (lower, point, upper))


METHODS = {"additive shift": additive, "OT map": ot_map, "entropic map": entropic}


def w2(A, B):
    """W2 between uniform samples A and B, from the exact plan."""
    return float(np.sqrt((exact_plan(A, B) * ot.dist(A, B)).sum()))


def split_floor(obs, rng):
    """Split-half noise floors for W2 and for the mean error: W2 between two random halves over sqrt(2), and half
    the distance between their means."""
    idx = rng.permutation(len(obs))
    h = len(obs) // 2
    a, b = obs[idx[:h]], obs[idx[h:2 * h]]
    return w2(a, b) / np.sqrt(2), float(np.linalg.norm(a.mean(0) - b.mean(0)) / 2)
