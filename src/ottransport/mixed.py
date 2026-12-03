"""Changes-in-changes for several outcomes at once, some of them discrete: a fixed continuous embedding of the
outcomes, an OT conditional flow on the embedded outcomes given each row's covariates, and a classifier that decodes
the flow's output (needs the `neural` extra). Ported from gabeschulman-nyu/mixed-outcome-transport at c13f6e0, which
calls the embedding a coding. docs/mixed_outcomes.md has the method and the ACS results.

Kinds of outcome:
  ordered: levels with an order (whole hours, weeks-worked bins), decoded by a classifier.
  ranked: an amount with many distinct values (annual earnings, 0 for every non-worker), decoded by its rank.
  categorical: levels with no order (insurance type), decoded by a classifier.
Embedding. Each level of an ordered or ranked outcome owns a slice of standard normal quantiles as wide as its weighted
share, [Phi^-1(F(h-)), Phi^-1(F(h))], and is embedded at the slice's midpoint Phi^-1((F(h-) + F(h)) / 2) plus Gaussian
noise with sd = the slice's width / sqrt(12), the sd of a uniform draw over the slice. Common levels get wide slices,
so the embedded marginal is close to N(0, 1) and a common value (40 hours, zero earnings) spreads over its own share of
the scale. A level never seen in the fitting rows gets an empty slice at its rank. Each categorical level is a vertex
of a regular simplex with unit edges in K - 1 dimensions plus N(0, SIGMA_CAT^2) noise per coordinate, so all levels
are equally far apart. Every embedded column is then standardized by the mean and sd of reference rows.
Flow. fit_embedded_flow fits v(z, s; x) whose flow from s = 0 to 1 moves the embedded period-0 outcomes to the
embedded period-1 outcomes, given each row's covariates x (FiLM layers of flow.Velocity). Each step draws `groups`
pairing blocks (such as demographic cells of a group) and `batch` rows per period in each, embeds their outcomes with
fresh noise, pairs the two minibatches of a block by the exact OT plan for the cost |z - z'|^2 + lam |x - x'|^2, and
regresses v(z_s, s; x0) on z1 - z0 at z_s = (1 - s) z0 + s z1 (Tong et al. 2024; Pooladian et al. 2023). The pairs are
different people (repeated cross-sections), so the covariate term of the cost is what pairs rows with similar x.
Decoding. A classifier (Decoder) gives p(level | embedded outcomes, covariates) for each ordered and categorical
outcome, and each level is drawn from it. A ranked outcome takes the level whose slice holds its value. With work =
(j, zero, nonzero), level 0 of outcome j means not working: those rows get 0 for every outcome in `zero`, and working
rows draw the outcomes in `nonzero` from their non-zero levels only.
"""
from __future__ import annotations

import numpy as np
import ot
import torch
from scipy.special import ndtr, ndtri
from torch import nn

from .cic import exact_plan
from .flow import Velocity, integrate

SIGMA_CAT = 0.3
EPS = 1e-6  # quantiles are clipped to [EPS, 1 - EPS]


def simplex(k):
    """Vertices (k, k - 1) of a regular simplex with unit edges, centred at 0."""
    e = np.eye(k) / np.sqrt(2)
    basis = np.linalg.qr(np.c_[np.ones(k), np.eye(k)[:, :k - 1]])[0][:, 1:]
    return (e - e.mean(0)) @ basis


class Ranks:
    """Levels of one outcome and their weighted CDF; the slice of N(0, 1) quantiles each level owns."""

    def __init__(self, y, w=None):
        self.levels, inv = np.unique(np.asarray(y, float), return_inverse=True)
        p = np.bincount(inv, weights=w, minlength=len(self.levels)).astype(float)
        self.cdf = np.r_[0.0, np.cumsum(p / p.sum())]
        self.cdf[-1] = 1.0

    def index(self, y):
        return np.searchsorted(self.levels, np.asarray(y, float))

    def embed(self, y, rng):
        y = np.asarray(y, float)
        a, b = (self.cdf[np.searchsorted(self.levels, y, s)] for s in ("left", "right"))
        lo, hi, mid = (ndtri(np.clip(p, EPS, 1 - EPS)) for p in (a, b, (a + b) / 2))
        return mid + (hi - lo) / np.sqrt(12) * rng.standard_normal(len(y))

    def lookup(self, z):
        k = np.searchsorted(self.cdf[1:], ndtr(np.asarray(z, float)), "left")
        return self.levels[np.minimum(k, len(self.levels) - 1)]


class OutcomeEmbedding:
    """Embeds rows of outcomes Y (n, k), column j of kind kinds[j], as Z (n, D), and decodes Z back to outcomes.

    Levels and shares come from the rows Y (weights w), the standardization from the rows ref of Y. `slices[j]` gives
    the columns of Z that hold outcome j."""

    def __init__(self, Y, kinds, w=None, ref=None, work=None, seed=0):
        Y = np.asarray(Y, float)
        self.kinds, self.work = list(kinds), work
        self.ranks = {j: Ranks(Y[:, j], w) for j, k in enumerate(self.kinds) if k != "categorical"}
        self.cats = {j: Ranks(Y[:, j], w) for j, k in enumerate(self.kinds) if k == "categorical"}
        self.vertex = {j: simplex(len(r.levels)) for j, r in self.cats.items()}
        widths = [self.vertex[j].shape[1] if j in self.vertex else 1 for j in range(len(self.kinds))]
        ends = np.cumsum([0] + widths)
        self.slices = [slice(a, b) for a, b in zip(ends[:-1], ends[1:])]
        raw = self._raw(Y if ref is None else Y[ref], np.random.default_rng(seed))
        self.m, self.s = raw.mean(0), raw.std(0).clip(1e-9)

    @property
    def heads(self):
        """Outcomes decoded by the classifier."""
        return [j for j, k in enumerate(self.kinds) if k != "ranked"]

    def levels(self, j):
        return (self.cats if j in self.cats else self.ranks)[j].levels

    def level_index(self, j, y):
        return (self.cats if j in self.cats else self.ranks)[j].index(y)

    def _raw(self, Y, rng):
        cols = []
        for j in range(len(self.kinds)):
            if j in self.cats:
                v = self.vertex[j]
                cols.append(v[self.cats[j].index(Y[:, j])] + SIGMA_CAT * rng.standard_normal((len(Y), v.shape[1])))
            else:
                cols.append(self.ranks[j].embed(Y[:, j], rng)[:, None])
        return np.hstack(cols)

    def encode(self, Y, rng):
        return (self._raw(np.asarray(Y, float), rng) - self.m) / self.s

    def decode(self, Z, decoder, X, rng):
        """Outcomes from embedded outcomes Z and the rows' covariates X: classifier draws for the ordered and
        categorical outcomes, the slice for the ranked ones, and the work rule (module docstring)."""
        Z = np.asarray(Z, float)
        raw = Z * self.s + self.m
        prob = decoder.prob(Z, X)
        out = np.empty((len(Z), len(self.kinds)))
        working = None
        if self.work is not None:
            j0 = self.work[0]
            out[:, j0] = self.levels(j0)[_draw(prob[j0], rng)]
            working = out[:, j0] != 0
        for j in range(len(self.kinds)):
            if self.work is not None and j == self.work[0]:
                continue
            if j in prob:
                p = prob[j].copy()
                if working is not None and j in self.work[2]:
                    p[working[:, None] & (self.levels(j) == 0)[None]] = 0.0
                out[:, j] = self.levels(j)[_draw(p, rng)]
            else:
                out[:, j] = self.ranks[j].lookup(raw[:, self.slices[j]][:, 0])
            if working is not None and j in self.work[1]:
                out[~working, j] = 0.0
        return out


def _draw(p, rng):
    """One level per row from unnormalized probabilities p (n, K), by the inverse CDF."""
    c = np.cumsum(p, 1)
    u = rng.random(len(p))[:, None] * c[:, -1:]
    return np.minimum((c < u).sum(1), p.shape[1] - 1)


class Decoder:
    """p(level | embedded outcomes Z, covariates X) for each ordered and categorical outcome: one MLP with a softmax
    head per outcome, fit by cross-entropy on rows (Y, X) embedded with fresh noise at every step and drawn with
    weights w. It sees the true pairs (level, noisy embedding), so it learns the posterior under the embedding's own
    noise."""

    def __init__(self, emb, Y, X, w=None, steps=3000, batch=4096, lr=1e-3, width=256, seed=0, device="cpu"):
        torch.manual_seed(seed)
        rng = np.random.default_rng([seed, 7])
        Y, X = np.asarray(Y, float), np.asarray(X, np.float32)
        self.device, self.heads = device, emb.heads
        self.k = [len(emb.levels(j)) for j in self.heads]
        target = np.column_stack([emb.level_index(j, Y[:, j]) for j in self.heads])
        d = int(emb.slices[-1].stop) + X.shape[1]
        self.net = nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, sum(self.k))).to(device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        p = None if w is None else np.asarray(w, float) / np.sum(w)
        self.trace = []
        for step in range(steps):
            i = rng.choice(len(Y), batch, p=p)
            z = emb.encode(Y[i], rng)
            inp = torch.as_tensor(np.hstack([z, X[i]]), dtype=torch.float32, device=device)
            t = torch.as_tensor(target[i], device=device)
            loss = sum(nn.functional.cross_entropy(lg, t[:, h])
                       for h, lg in enumerate(self.net(inp).split(self.k, -1)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 250 == 0 or step == steps - 1:
                self.trace.append((step, float(loss.detach())))
        self.net.eval()

    @torch.no_grad()
    def prob(self, Z, X):
        """{outcome column: (n, levels) posterior probabilities} for embedded outcomes Z."""
        out = {j: [] for j in self.heads}
        for i in np.array_split(np.arange(len(Z)), max(1, len(Z) // 50_000)):
            inp = torch.as_tensor(np.hstack([Z[i], X[i]]), dtype=torch.float32, device=self.device)
            for j, lg in zip(self.heads, self.net(inp).split(self.k, -1)):
                out[j].append(torch.softmax(lg.double(), -1).cpu().numpy())
        return {j: np.vstack(v) for j, v in out.items()}


class EmbeddedFlow:
    """A fitted flow on embedded outcomes: the network and the mean of the embedded period-0 rows."""

    def __init__(self, model, mu):
        self.model, self.mu = model, mu

    def transport(self, z, x, steps=32, chunk=20_000):
        """Push embedded outcomes z (n, d) through the flow, row i with covariates x[i]."""
        dev = next(self.model.parameters()).device
        out = []
        for i in np.array_split(np.arange(len(z)), max(1, len(z) // chunk)):
            zt = torch.as_tensor(np.asarray(z[i] - self.mu, dtype=np.float32), device=dev)
            xt = torch.as_tensor(np.asarray(x[i], dtype=np.float32), device=dev)
            out.append(integrate(self.model, zt, xt, steps).cpu().numpy() + self.mu)
        return np.vstack(out)


def fit_embedded_flow(y0, x0, b0, y1, x1, b1, embed, lam=1.0, seed=0, steps=4000, groups=8, batch=256,
                      lr=1e-3, val_frac=0.1, eval_every=200, w0=None, w1=None, device="cpu", **kw):
    """Flow given each row's covariates on embedded outcomes, for covariates that are fixed over time.

    Rows of period 0 (outcomes y0, covariates x0, pairing block b0) and period 1 (y1, x1, b1); blocks numbered 0..B-1.
    embed(Y, rng) embeds outcomes (fresh noise at each call); covariates enter as given (standardize them first). Each
    step draws `groups` blocks and `batch` rows per period in each (weighted by w0, w1 if given) and pairs them by
    exact OT on the joint cost (module docstring). Embedded outcomes are centered at the mean of embedded y0. Returns
    the EmbeddedFlow at the best held-out loss (val_frac of each block) and diagnostics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = embed(y0, rng).mean(0).astype(np.float32)
    X0, X1 = (np.asarray(a, dtype=np.float32) for a in (x0, x1))
    B = int(max(b0.max(), b1.max())) + 1

    def split(b):
        tr, va = {}, {}
        for k in range(B):
            idx = rng.permutation(np.flatnonzero(b == k))
            m = int(round(val_frac * len(idx)))
            va[k], tr[k] = idx[:m], idx[m:]
        return tr, va

    (tr0, va0), (tr1, va1) = split(np.asarray(b0)), split(np.asarray(b1))
    ok = [k for k in range(B) if min(len(tr0[k]), len(va0[k]), len(tr1[k]), len(va1[k])) > 1]

    def pick(idx, w):
        p = None if w is None else np.asarray(w, float)[idx] / np.asarray(w, float)[idx].sum()
        return rng.choice(idx, batch, p=p, replace=p is not None or len(idx) < batch)

    def draw(p0, p1, ks):
        a, b, c = [], [], []
        for k in ks:
            i0, i1 = pick(p0[k], w0), pick(p1[k], w1)
            z0, z1 = (embed(y[i], rng).astype(np.float32) - mu for y, i in ((y0, i0), (y1, i1)))
            j = exact_plan(np.hstack([z0, np.sqrt(lam) * X0[i0]]), np.hstack([z1, np.sqrt(lam) * X1[i1]])).argmax(1)
            a.append(z0), b.append(z1[j]), c.append(X0[i0])
        za, zb, cx = (torch.as_tensor(np.stack(v)).to(device) for v in (a, b, c))
        return za, zb, torch.rand(len(ks), batch).to(device), cx

    model = Velocity(mu.shape[0], X0.shape[1], **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def loss(a, b, s, cx):
        zs = (1 - s[..., None]) * a + s[..., None] * b
        return ((model(zs, s, cx) - (b - a)) ** 2).sum(-1).mean()

    val = [draw(va0, va1, rng.choice(ok, groups)) for _ in range(8)]
    best, best_state, best_step, log = np.inf, None, 0, []
    for step in range(steps + 1):
        if step % eval_every == 0:
            with torch.no_grad():
                v = float(np.mean([loss(*b).item() for b in val]))
            log.append((step, v))
            if v < best:
                best, best_step = v, step
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if step == steps:
            break
        opt.zero_grad()
        loss(*draw(tr0, tr1, rng.choice(ok, groups))).backward()
        opt.step()
        sched.step()
    model.load_state_dict(best_state)
    model.eval()
    return EmbeddedFlow(model, mu), dict(best_step=best_step, best_val=best, n_blocks=len(ok), log=log)


def ot_match(A, B, Q):
    """Row of B that each row of Q is sent to: the exact OT plan from A to B (equal sizes, so a permutation), extended
    to Q by nearest neighbour in A (Torous et al., Sec. 3.3). Each query takes its match's observed values, so
    discrete outcomes stay on their levels."""
    j = exact_plan(A, B).argmax(1)
    return j[ot.dist(Q, A).argmin(1)]
