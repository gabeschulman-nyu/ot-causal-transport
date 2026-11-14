"""Synthetic check of the four methods, in a few minutes on a laptop (`make smoke`).

Groups g = 1..G each have a latent location a_g. Controls are Y(0) = U with U ~ N(a_g, I); treated are
Y(1) = 1 + a_g + s(a_g) (U - a_g) with slope s(a) = 1.5 + 0.5 tanh(a_1). The map depends on the group only through
a_g, which the group's control mean V_g estimates, so changes-in-changes given V holds. Without V the methods use
one map for every group; given V, the additive shift and the OT and entropic maps use a location model linear in V
(which misses the slope's dependence on V), and the Monge-gap network takes V as input. Each group is held out in
turn and scored by W2 to its treated sample over the split-half noise floor (1 is as good as the sample allows).

    uv run python scripts/demo_synthetic.py
"""
import argparse
import functools

import numpy as np
import pandas as pd

from ottransport.cic import Ctx, additive, entropic, naive, ot_map, split_floor, w2
from ottransport.monge_gap import monge_gap


def make_groups(n_groups=12, n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        a = rng.normal(size=2)
        s = 1.5 + 0.5 * np.tanh(a[0])
        for t in (0, 1):
            u = a + rng.normal(size=(n, 2))
            y = u if t == 0 else 1 + a + s * (u - a)
            rows.append(pd.DataFrame(dict(group=g, t=t, y1=y[:, 0], y2=y[:, 1])))
    d = pd.concat(rows, ignore_index=True).assign(one=1.0)
    v = d[d.t == 0].groupby("group")[["y1", "y2"]].mean().set_axis(["v1", "v2"], axis=1)
    return d.join(v, on="group")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=12)
    ap.add_argument("--held-out", type=int, default=2, help="score the first k groups, each held out in turn")
    ap.add_argument("--steps", type=int, default=600, help="Monge-gap training steps")
    args = ap.parse_args()
    d = make_groups(args.groups)
    ycols, wsets = ["y1", "y2"], {"none": ["one"], "control mean": ["v1", "v2"]}
    methods = {"additive shift": additive, "OT map": ot_map, "entropic map": functools.partial(entropic, eps=0.05),
               "Monge-gap map": functools.partial(monge_gap, group="group", steps=args.steps, eval_every=100)}
    rows = []
    for g in range(args.held_out):
        S, T = d[d.group != g], d[d.group == g]
        Tc, obs = T[T.t == 0], T[T.t == 1][ycols].to_numpy()
        floor = split_floor(obs, np.random.default_rng(g))[0]
        runs = [("none", "naive (source treated)", naive)]
        runs += [(w, m, f) for w in wsets for m, f in methods.items()]
        for w, m, f in runs:
            pred = f(Ctx(S[S.t == 0], S[S.t == 1], Tc, ycols, wsets[w], seed=g))
            rows.append(dict(group=g, wset=w, method=m, ratio=w2(pred, obs) / floor))
    r = pd.DataFrame(rows).groupby(["wset", "method"], sort=False).ratio.median().round(2)
    print("W2 to the held-out group's treated sample / noise floor, median over held-out groups")
    print(r.to_string())


if __name__ == "__main__":
    main()
