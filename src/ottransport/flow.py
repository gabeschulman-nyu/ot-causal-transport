"""Conditional flow matching with OT couplings within conditions (needs the `neural` extra). Ported from
gabeschulman-nyu/tahoe-cic-flow at b9ac3cc.

A velocity field v_theta(y, s; c) is fit so that its flow from s = 0 to 1 carries the period-0 outcomes of a
condition to its period-1 outcomes. A condition is a covariate cell (and optionally a group); its features c enter
through FiLM layers. Each training step draws `groups` conditions and `batch` units per period in each, pairs the
two minibatches of a condition by their exact OT plan (cic.exact_plan), and regresses v on the straight-line
velocity y1 - y0 at y_s = (1 - s) y0 + s y1 (Tong et al. 2024; Pooladian et al. 2023). With coupling='independent'
the pairs are random, which is plain conditional flow matching: the flow still has the right marginals but its map
is not the OT map. The prediction integrates the flow from new period-0 outcomes, each with its own condition.
An optional DeepSets embedding of a condition's period-0 sample (Meta Flow Matching) is kept from the original.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .cic import Ctx, exact_plan

DIAGNOSTICS: list[dict] = []  # appended by each fit, read by the runner


class FiLMBlock(nn.Module):
    """h + W2 SiLU(W1 FiLM(LayerNorm(h))), with FiLM(x) = (1 + gamma) x + beta from the condition embedding."""

    def __init__(self, width, cond):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(cond, 2 * width)
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, e):
        gamma, beta = self.film(e).chunk(2, -1)
        return h + self.fc2(nn.functional.silu(self.fc1((1 + gamma) * self.norm(h) + beta)))


class SetEncoder(nn.Module):
    """DeepSets: rho(mean_i psi(y_i)) over a group's controls."""

    def __init__(self, d, width=128, out=16):
        super().__init__()
        self.psi = nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out))

    def forward(self, sets):  # (K, m, d) -> (K, out)
        return self.rho(self.psi(sets).mean(1))


class Velocity(nn.Module):
    """v(y, t; w, set) with residual FiLM blocks conditioned on Fourier features of t, w and the set embedding."""

    def __init__(self, d, p, width=256, depth=4, set_dim=0, cond=128, n_freq=8):
        super().__init__()
        self.register_buffer("freq", math.pi * 2.0 ** torch.arange(n_freq, dtype=torch.float32))
        self.set_enc = SetEncoder(d, out=set_dim) if set_dim else None
        self.embed = nn.Sequential(nn.Linear(2 * n_freq + 1 + p + set_dim, cond), nn.SiLU(), nn.Linear(cond, cond),
                                   nn.SiLU())
        self.inp = nn.Linear(d, width)
        self.blocks = nn.ModuleList(FiLMBlock(width, cond) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d))

    def context(self, w, sets=None):
        """Group condition (K, p + set_dim) from covariates w (K, p) and control sets (K, m, d)."""
        return w if self.set_enc is None else torch.cat([w, self.set_enc(sets)], -1)

    def forward(self, y, t, ctx):
        tf = t[..., None] * self.freq
        e = self.embed(torch.cat([t[..., None], tf.sin(), tf.cos(), ctx], -1))
        h = self.inp(y)
        for b in self.blocks:
            h = b(h, e)
        return self.out(h)


@torch.no_grad()
def integrate(model, y, ctx, steps=32):
    """Fixed-step RK4 from t = 0 to 1; ctx broadcasts against y."""
    h = 1.0 / steps
    for k in range(steps):
        t = torch.full(y.shape[:-1], k * h, device=y.device)
        k1 = model(y, t, ctx)
        k2 = model(y + h / 2 * k1, t + h / 2, ctx)
        k3 = model(y + h / 2 * k2, t + h / 2, ctx)
        k4 = model(y + h * k3, t + h, ctx)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def _pair(a, b):
    """Rows of b matched to the rows of a by the exact OT plan; equal sizes make the plan a permutation."""
    return b[exact_plan(a, b).argmax(1)]


def transport_rows(fit, y, ctx, steps=32):
    """Push outcomes y (n, d) through the flow, row i with condition features ctx[i] (no set embedding)."""
    dev = next(fit.model.parameters()).device
    yt = torch.as_tensor(np.asarray(y - fit.mu, dtype=np.float32), device=dev)
    c = torch.as_tensor(np.asarray(ctx, dtype=np.float32), device=dev)
    return integrate(fit.model, yt, c, steps).cpu().numpy() + fit.mu


class FlowFit:
    """A fitted flow: groups' controls and covariates, the network, and the transport of new controls."""

    def __init__(self, model, mu, set_size):
        self.model, self.mu, self.set_size = model, mu, set_size

    def context(self, w, controls, rng):
        """Condition for one group from its covariate row w and its controls (all of them, up to set_size * 8)."""
        w = torch.as_tensor(np.asarray(w, dtype=np.float32))[None]
        if self.model.set_enc is None:
            return self.model.context(w)
        idx = rng.permutation(len(controls))[:self.set_size * 8]
        s = torch.as_tensor(np.asarray(controls[idx] - self.mu, dtype=np.float32))[None]
        with torch.no_grad():
            return self.model.context(w, s)

    def transport(self, y, w, controls, rng, steps=32):
        """Push controls y (n, d) of one group with covariate w (p,) through the flow."""
        ctx = self.context(w, controls, rng)
        yt = torch.as_tensor(np.asarray(y - self.mu, dtype=np.float32))
        return integrate(self.model, yt, ctx.expand(len(yt), -1), steps).numpy() + self.mu


def fit_flow(y0, g0, y1, g1, context, set_size=0, seed=0, steps=4000, groups=16, batch=128, lr=1e-3,
             sigma=0.0, coupling="minibatch", val_frac=0.1, eval_every=200, w0=None, w1=None, device="cpu", **kw):
    """Fit v on source controls (y0, group g0) and treated (y1, g1); outcomes centered at the mean of y0 (not
    scaled), groups coded 0..G-1, context of shape (G, p). set_size > 0 adds a DeepSets embedding of set_size
    random controls of the group.
    coupling='minibatch' pairs each minibatch by exact OT; 'group' pairs by one exact plan per group fit once on
    equal-size subsamples of its arms; 'independent' pairs at random. Weights w0, w1 (survey weights) make the
    minibatch draws weighted, with replacement. The network trains on `device`; pairing and sampling stay on the
    CPU, so a fit is the same on any device up to floating point. Returns the FlowFit at the best held-out loss
    and diagnostics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = y0.mean(0)
    Y0, Y1 = (np.asarray(a - mu, dtype=np.float32) for a in (y0, y1))
    V = torch.as_tensor(np.asarray(context, dtype=np.float32)).to(device)
    G, d = len(V), Y0.shape[1]

    def split(g):
        tr, va = {}, {}
        for k in range(G):
            idx = rng.permutation(np.flatnonzero(g == k))
            m = int(round(val_frac * len(idx)))
            va[k], tr[k] = idx[:m], idx[m:]
        return tr, va

    (tr0, va0), (tr1, va1) = split(np.asarray(g0)), split(np.asarray(g1))
    ok = [k for k in range(G) if min(len(tr0[k]), len(va0[k]), len(tr1[k]), len(va1[k])) > 1]
    all0 = {k: np.flatnonzero(np.asarray(g0) == k) for k in ok}  # every control of the group, for the set input

    plans = {}
    if coupling == "group":
        for k in ok:
            for part, (p0, p1) in (("tr", (tr0, tr1)), ("va", (va0, va1))):
                m = min(len(p0[k]), len(p1[k]))
                a, b = rng.choice(p0[k], m, replace=False), rng.choice(p1[k], m, replace=False)
                plans[part, k] = (a, b[exact_plan(Y0[a], Y1[b]).argmax(1)])

    def pick(idx, w):
        if w is None:
            return rng.choice(idx, batch, replace=len(idx) < batch)
        p = np.asarray(w, float)[idx]
        return rng.choice(idx, batch, p=p / p.sum())

    def draw(p0, p1, ks, part):
        a, b = [], []
        for k in ks:
            if coupling == "group":
                i0, i1 = plans[part, k]
                j = rng.choice(len(i0), batch, replace=len(i0) < batch)
                a.append(Y0[i0[j]]), b.append(Y1[i1[j]])
            else:
                i0, i1 = pick(p0[k], w0), pick(p1[k], w1)
                a.append(Y0[i0]), b.append(Y1[i1] if coupling == "independent" else _pair(Y0[i0], Y1[i1]))
        x0, x1 = torch.as_tensor(np.stack(a)).to(device), torch.as_tensor(np.stack(b)).to(device)
        t = torch.rand(len(ks), batch).to(device)
        sets = None
        if set_size:
            sets = torch.as_tensor(np.stack([Y0[rng.choice(all0[k], set_size, replace=len(all0[k]) < set_size)]
                                             for k in ks])).to(device)
        return x0, x1, t, V[ks], sets

    model = Velocity(d, V.shape[1], set_dim=16 if set_size else 0, **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def loss(x0, x1, t, w, sets):
        tt = t[..., None]
        yt = (1 - tt) * x0 + tt * x1 + sigma * torch.randn_like(x0)
        ctx = model.context(w, sets)[:, None, :].expand(-1, x0.shape[1], -1)
        return ((model(yt, t, ctx) - (x1 - x0)) ** 2).sum(-1).mean()

    val = [draw(va0, va1, rng.choice(ok, groups), "va") for _ in range(8)]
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
        loss(*draw(tr0, tr1, rng.choice(ok, groups), "tr")).backward()
        opt.step()
        sched.step()
    model.load_state_dict(best_state)
    model.eval()
    return FlowFit(model, mu, set_size), dict(best_step=best_step, best_val=best, n_groups=len(ok), log=log)


def cfm_fit(c: Ctx, group: str = "group", set_size: int = 0, seed: int = 0, **kw):
    """Fit the flow on every source cell of a Ctx, matching within source groups; the group covariate is its W."""
    names = np.unique(np.concatenate([c.Sc[group].to_numpy(), c.St[group].to_numpy()]))
    code = {n: i for i, n in enumerate(names)}
    g0, g1 = c.Sc[group].map(code).to_numpy(), c.St[group].map(code).to_numpy()
    W0 = c.w(c.Sc)
    ctx = np.zeros((len(names), W0.shape[1]))
    ctx[g0] = W0
    fit, diag = fit_flow(c.y(c.Sc), g0, c.y(c.St), g1, np.nan_to_num(ctx), set_size=set_size, seed=seed, **kw)
    fit.groups = dict(code=code, g0=g0, g1=g1, w=np.nan_to_num(ctx))
    return fit, diag


def cfm(c: Ctx, group: str = "group", set_size: int = 0, seed: int = 0, **kw):
    """Changes-in-changes with an OT conditional flow: fit on the source groups, then integrate the target controls.
    With W constant and set_size 0, one flow serves every group."""
    fit, diag = cfm_fit(c, group, set_size, seed, **kw)
    DIAGNOSTICS.append(dict(method="flow", set_size=set_size, **{k: v for k, v in diag.items() if k != "log"}))
    yt = c.y(c.Tc)
    wt = np.nan_to_num(c.w(c.Tc)[0])
    return c.out(fit.transport(yt, wt, yt, np.random.default_rng(seed)))


def fit_flow_x(y0, x0, b0, y1, x1, b1, lam=1.0, seed=0, steps=4000, groups=8, batch=256, lr=1e-3, val_frac=0.1,
               eval_every=200, w0=None, w1=None, device="cpu", **kw):
    """Flow given each row's own covariates: v(y, s; x), for covariates that are fixed over time.

    Rows of period 0 (y0, covariates x0, pairing block b0) and period 1 (y1, x1, b1); blocks coded 0..B-1, such as
    coarse cells by group. Each step draws `groups` blocks and `batch` rows per period in each (weighted by w0, w1
    if given), pairs the two minibatches of a block by the exact OT plan for the cost |y - y'|^2 + lam |x - x'|^2,
    and regresses v(y_s, s; x0) on y1 - y0. A large lam pairs rows with close covariates; within a block the pairs
    can cross the finer cells. Outcomes are centered at the mean of y0; covariates enter as given (standardize them
    first). Returns a FlowFit for transport_rows (row i with covariates x[i]) and diagnostics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = y0.mean(0)
    Y0, Y1 = (np.asarray(a - mu, dtype=np.float32) for a in (y0, y1))
    X0, X1 = (np.asarray(a, dtype=np.float32) for a in (x0, x1))
    Z0, Z1 = np.hstack([Y0, np.sqrt(lam) * X0]), np.hstack([Y1, np.sqrt(lam) * X1])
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
            j = exact_plan(Z0[i0], Z1[i1]).argmax(1)
            a.append(Y0[i0]), b.append(Y1[i1][j]), c.append(X0[i0])
        x0_, x1_, cx = (torch.as_tensor(np.stack(v)).to(device) for v in (a, b, c))
        return x0_, x1_, torch.rand(len(ks), batch).to(device), cx

    model = Velocity(Y0.shape[1], X0.shape[1], **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def loss(a, b, t, cx):
        yt = (1 - t[..., None]) * a + t[..., None] * b
        return ((model(yt, t, cx) - (b - a)) ** 2).sum(-1).mean()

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
    return FlowFit(model, mu, 0), dict(best_step=best_step, best_val=best, n_blocks=len(ok), log=log)
