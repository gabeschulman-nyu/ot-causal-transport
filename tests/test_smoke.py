import numpy as np
import pandas as pd
import pytest

from ottransport.cic import Ctx, additive, entropic, entropic_map, entropic_potential, ot_map, tensorized_cic, w2


def test_w2_identity_and_shift():
    x = np.random.default_rng(0).normal(size=(500, 2))
    assert w2(x, x) < 1e-9
    assert abs(w2(x, x + [3.0, 4.0]) - 5.0) < 1e-6


def groups_task(n_groups=12, n=300, seed=0):
    """Groups differ in the law of U; every group shares k(y) = 1 + 1.5 y (spread changes, so the shift is wrong)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        loc = rng.normal(size=2)
        for t in (0, 1):
            u = loc + rng.normal(size=(n, 2))
            y = u if t == 0 else 1 + 1.5 * u
            rows.append(pd.DataFrame(dict(group=g, t=t, y1=y[:, 0], y2=y[:, 1], one=1.0)))
    d = pd.concat(rows, ignore_index=True)
    S, T = d[d.group != 0], d[d.group == 0]
    c = Ctx(S[S.t == 0], S[S.t == 1], T[T.t == 0], ["y1", "y2"], ["one"])
    truth = 1 + 1.5 * T[T.t == 0][["y1", "y2"]].to_numpy()
    return c, truth


def test_ot_and_entropic_maps_beat_the_shift_when_the_spread_changes():
    c, truth = groups_task()
    err = lambda p: np.median(np.linalg.norm(p - truth, axis=1))  # noqa: E731
    e_ot, e_ent, e_add = err(ot_map(c)), err(entropic(c, eps=0.05)), err(additive(c))
    assert e_ent < 0.2 and e_ot < 0.3 and e_add > 2 * max(e_ent, e_ot)  # about 0.10, 0.16, 0.58


def test_entropic_map_shrinks_toward_the_mean_as_eps_grows():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(400, 1)), 2 * rng.normal(size=(400, 1))
    q = np.array([[1.0]])
    small = entropic_map(B, entropic_potential(A, B, 0.01), 0.01, q)[0, 0]
    large = entropic_map(B, entropic_potential(A, B, 10.0), 10.0, q)[0, 0]
    assert abs(small - 2.0) < 0.2 and abs(large - B.mean()) < abs(small - B.mean())


def test_monge_gap_map_learns_a_shared_map_across_groups():
    pytest.importorskip("torch")
    from ottransport.monge_gap import monge_gap

    c, truth = groups_task()
    pred = monge_gap(c, group="group", steps=600, eval_every=100)
    assert np.median(np.linalg.norm(pred - truth, axis=1)) < 0.35


def test_cic_per_coordinate_equals_the_ot_map_in_one_dimension():
    rng = np.random.default_rng(0)
    f = lambda y: pd.DataFrame(dict(y=y, one=1.0))  # noqa: E731
    y0, y1, yt = rng.normal(size=400), np.exp(rng.normal(size=400)), rng.normal(size=300) + 0.3
    c = Ctx(f(y0), f(y1), f(yt), ["y"], ["one"], standardize=False)
    a, b = tensorized_cic(c), ot_map(c)
    assert np.median(np.abs(a - b)) < 0.05  # both are the monotone rearrangement, up to the extension


def test_entropic_plan_draws_split_an_atom_and_match_the_map_on_average():
    from ottransport.cic import entropic_draws

    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(400, 1)), 2 * rng.normal(size=(400, 1))
    g = entropic_potential(A, B, 0.5)
    q = np.zeros((4000, 1))
    draws = entropic_draws(B, g, 0.5, q, rng)
    assert draws.std() > 0.5 and abs(draws.mean() - entropic_map(B, g, 0.5, q[:1])[0, 0]) < 0.05


def _mean(F):
    return float(np.sum(np.arange(len(F)) * np.diff(np.r_[0.0, F])))


def test_discrete_cic_matches_the_binary_examples_of_athey_and_imbens():
    from ottransport.cic import discrete_cic_cdfs

    # Bounds: E[Y01] > E[Y00], so E[Y^N_11] lies in [E[Y10], 1].
    lo, pt, hi = discrete_cic_cdfs([0.8, 0.2], [0.5, 0.5], [0.6, 0.4])
    assert _mean(lo) == pytest.approx(1.0) and _mean(hi) == pytest.approx(0.4)
    assert _mean(hi) <= _mean(pt) <= _mean(lo)
    # Point identification under conditional independence: E[Y00] .2, E[Y01] .8, E[Y10] .5 give .875.
    assert _mean(discrete_cic_cdfs([0.8, 0.2], [0.2, 0.8], [0.5, 0.5])[1]) == pytest.approx(0.875)


def test_discrete_cic_bounds_collapse_without_a_time_change_and_hold_the_point():
    from ottransport.cic import discrete_cic_cdfs

    rng = np.random.default_rng(0)
    p00, p01, p10 = (rng.random(8) * (rng.random(8) > 0.2) + 1e-3 * (i == 0) for i in range(3))
    lo, pt, hi = discrete_cic_cdfs(p00, p00, p10)
    assert np.allclose(lo, hi) and np.allclose(pt, hi)
    lo, pt, hi = discrete_cic_cdfs(p00, p01, p10)
    assert np.all(lo <= pt + 1e-12) and np.all(pt <= hi + 1e-12)
    assert all(np.all(np.diff(f) >= -1e-12) and f[-1] == pytest.approx(1.0) for f in (lo, pt, hi))
    lo, pt, hi = discrete_cic_cdfs(p00, p01, p00)
    assert np.allclose(pt, np.cumsum(p01) / p01.sum())
