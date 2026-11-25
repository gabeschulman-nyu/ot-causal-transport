import numpy as np
import pandas as pd
import pytest

from ottransport.cic import Ctx

torch = pytest.importorskip("torch")
from ottransport.flow import cfm  # noqa: E402


def groups_task(scale_by_group=False, n_groups=16, n=300, seed=0):
    """Groups differ in the location of U. The shared map is k(y) = 1 + 1.5 y; with scale_by_group the map is
    k_v(y) = v + s(v)(y - v) + 1 with v the mean of the group's control law and s(v) = 1.5 + 0.8 tanh(v_1). In both
    cases the map is the OT map between the group's arms."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        loc = rng.normal(size=2)
        s = 1.5 + 0.8 * np.tanh(loc[0]) if scale_by_group else 1.5
        u = loc + rng.normal(size=(2, n, 2))
        for t in (0, 1):
            y = u[t] if t == 0 else (1 + loc + s * (u[t] - loc) if scale_by_group else 1 + 1.5 * u[t])
            rows.append(pd.DataFrame(dict(group=g, t=t, y1=y[:, 0], y2=y[:, 1], one=1.0, z1=loc[0], z2=loc[1])))
    d = pd.concat(rows, ignore_index=True)
    S, T = d[d.group != 0], d[d.group == 0]
    yt = T[T.t == 0][["y1", "y2"]].to_numpy()
    loc0 = T[["z1", "z2"]].iloc[0].to_numpy()
    s0 = 1.5 + 0.8 * np.tanh(loc0[0]) if scale_by_group else 1.5
    truth = 1 + loc0 + s0 * (yt - loc0) if scale_by_group else 1 + 1.5 * yt
    return S, T, truth


def err(p, truth):
    return float(np.median(np.linalg.norm(p - truth, axis=1)))


def test_flow_learns_a_shared_map_across_groups():
    S, T, truth = groups_task()
    c = Ctx(S[S.t == 0], S[S.t == 1], T[T.t == 0], ["y1", "y2"], ["one"])
    assert err(cfm(c, steps=600, groups=8, batch=64, width=64, depth=2), truth) < 0.3


def test_line_context_recovers_a_map_that_varies_across_groups():
    S, T, truth = groups_task(scale_by_group=True, n_groups=24)
    mk = lambda w: Ctx(S[S.t == 0], S[S.t == 1], T[T.t == 0], ["y1", "y2"], w)  # noqa: E731
    kw = dict(steps=1000, groups=8, batch=64, width=64, depth=2)
    e_mean = err(cfm(mk(["z1", "z2"]), **kw), truth)
    e_set = err(cfm(mk(["one"]), set_size=64, **kw), truth)
    e_none = err(cfm(mk(["one"]), **kw), truth)
    assert e_mean < 0.35 and e_set < 0.45 and e_none > 1.3 * max(e_mean, e_set)
