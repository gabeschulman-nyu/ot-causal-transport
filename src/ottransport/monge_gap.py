"""Monge-gap maps for changes-in-changes across groups (needs the `neural` extra).

The map is T(y; v) = y + g_theta(y, v), an MLP whose last layer starts at zero (T starts at the identity), with v a
group-level context (for example the mean of the group's controls). Following Uscidda and Cuturi (ICML 2023,
arXiv 2302.04953), it is fit by

    min_theta  mean_k S_eps(T # mu_0^k, mu_1^k) + lam * mean_k M(T; mu_0^k),
    M(T; rho) = int c(y, T(y)) d rho(y) - W_{c,eps}(rho, T # rho),

with k over source groups, mu_t^k the group's arm-t law, S_eps the debiased Sinkhorn divergence and M the Monge
gap, which is zero when T is c-optimal from rho to T # rho. Under the changes-in-changes model every group shares
the map given v, so each group's controls are matched to that group's treated cells only. Each step draws
`groups` source groups and `batch` cells per arm in each.

Entropic OT values are <P, C> with the plan P computed on detached points, so their gradient is the gradient of
the entropic OT value (envelope theorem). Nothing in the objective controls T away from the source controls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .cic import Ctx

DIAGNOSTICS: list[dict] = []  # appended by each fit, read by the runner


def _cost(a, b):
    return torch.cdist(a, b) ** 2 / a.shape[-1]


def _ot_value(a, b, eps, iters):
    """Batched entropic OT value <P, C(a, b)> for uniform weights; a, b of shape (K, n, d)."""
    with torch.no_grad():
        C = _cost(a, b)
        n, m = C.shape[-2:]
        f, g = torch.zeros(C.shape[:-1], dtype=C.dtype), torch.zeros(C.shape[0], m, dtype=C.dtype)
        for _ in range(iters):
            f = -eps * torch.logsumexp((g[:, None, :] - C) / eps - np.log(m), dim=2)
            g = -eps * torch.logsumexp((f[:, :, None] - C) / eps - np.log(n), dim=1)
        P = torch.exp((f[:, :, None] + g[:, None, :] - C) / eps - np.log(n) - np.log(m))
    return (P * _cost(a, b)).sum((1, 2))


class GroupMap(nn.Module):
    """T(y; v) = y + g(y, v)."""

    def __init__(self, d, p, width=128, depth=3):
        super().__init__()
        layers, k = [], d + p
        for _ in range(depth):
            layers += [nn.Linear(k, width), nn.SiLU()]
            k = width
        self.net = nn.Sequential(*layers, nn.Linear(width, d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y, v):
        return y + self.net(torch.cat([y, v], -1))


def fit_monge_gap(y0, g0, y1, g1, context, seed=0, eps=0.05, lam=1.0, steps=3000, groups=8, batch=128,
                  lr=1e-3, sinkhorn_iters=30, val_frac=0.1, eval_every=100, **kw):
    """Fit T on source controls (y0, group g0) and treated (y1, g1); outcomes standardized, groups coded 0..G-1,
    context of shape (G, p) (p may be 0). Returns the module at the best held-out loss and diagnostics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Y0, Y1 = (torch.as_tensor(np.asarray(a, dtype=np.float64)) for a in (y0, y1))
    V = torch.as_tensor(np.asarray(context, dtype=np.float64))
    G = len(V)

    def split(g):
        tr, va = {}, {}
        for k in range(G):
            idx = rng.permutation(np.flatnonzero(g == k))
            m = int(round(val_frac * len(idx)))
            va[k], tr[k] = idx[:m], idx[m:]
        return tr, va

    (tr0, va0), (tr1, va1) = split(np.asarray(g0)), split(np.asarray(g1))
    ok = [k for k in range(G) if min(len(tr0[k]), len(va0[k]), len(tr1[k]), len(va1[k])) > 0]

    def draw(p0, p1, ks):
        i0 = np.stack([rng.choice(p0[k], batch) for k in ks])
        i1 = np.stack([rng.choice(p1[k], batch) for k in ks])
        return Y0[i0], Y1[i1], V[ks][:, None, :].expand(-1, batch, -1)

    model = GroupMap(Y0.shape[1], V.shape[1], **kw).double()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def loss(a, b, v):
        ta = model(a, v)
        ot = lambda x, y: _ot_value(x, y, eps, sinkhorn_iters)  # noqa: E731
        fit = ot(ta, b) - 0.5 * ot(ta, ta) - 0.5 * ot(b, b)  # debiased Sinkhorn divergence per group
        gap = _cost(a, ta).diagonal(dim1=1, dim2=2).mean(1) - ot(a, ta)
        return (fit + lam * gap).mean(), fit.mean().item(), gap.mean().item()

    val = [draw(va0, va1, rng.choice(ok, groups)) for _ in range(8)]
    best, best_state, best_step, log = np.inf, None, 0, []
    for step in range(steps + 1):
        if step % eval_every == 0:
            with torch.no_grad():
                parts = [loss(*b) for b in val]
            v = float(np.mean([p[0].item() for p in parts]))
            log.append((step, v, float(np.mean([p[1] for p in parts])), float(np.mean([p[2] for p in parts]))))
            if v < best:
                best, best_step = v, step
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if step == steps:
            break
        opt.zero_grad()
        total, _, _ = loss(*draw(tr0, tr1, rng.choice(ok, groups)))
        total.backward()
        opt.step()
        sched.step()
    model.load_state_dict(best_state)
    _, vf, vg = log[[s for s, *_ in log].index(best_step)][1:]
    return model, dict(best_step=best_step, best_val=best, val_fit=vf, val_gap=vg, n_groups=len(ok))


def monge_gap(c: Ctx, group: str = "group", seed: int = 0, **kw):
    """Changes-in-changes with a Monge-gap map fit on every source cell, matching within source groups. The
    network's context is the group's W (constant within a group), which the target supplies at its own value;
    with a constant W the map is the same for every group."""
    names = np.unique(np.concatenate([c.Sc[group].to_numpy(), c.St[group].to_numpy()]))
    code = {n: i for i, n in enumerate(names)}
    g0, g1 = c.Sc[group].map(code).to_numpy(), c.St[group].map(code).to_numpy()
    ctx = pd.DataFrame(c.w(c.Sc)).groupby(g0).first().reindex(range(len(names))).to_numpy()
    mu = c.y(c.Sc).mean(0)
    model, diag = fit_monge_gap(c.y(c.Sc) - mu, g0, c.y(c.St) - mu, g1, np.nan_to_num(ctx), seed=seed, **kw)
    DIAGNOSTICS.append(dict(method="Monge-gap map", **diag))
    with torch.no_grad():
        yt = torch.as_tensor(c.y(c.Tc) - mu, dtype=torch.float64)
        out = model(yt, torch.as_tensor(np.array(c.w(c.Tc), dtype=np.float64))).numpy()
    return c.out(out + mu)
