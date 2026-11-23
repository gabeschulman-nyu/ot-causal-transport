import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax

from ottransport.sinkhorn import SinkhornMap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from entropic_study import (halves, inference, interval_rows, projections, select_fractions, sliced_w2,
                            synthetic)  # noqa: E402


def dense_barycenter(a, b, q, eps):
    c = cdist(a, b, "sqeuclidean") / (2 * eps)
    g = np.zeros(len(b))
    for _ in range(300):
        f = -logsumexp(g - c, axis=1)
        g = -logsumexp(f[:, None] - c, axis=0)
    return softmax(g - cdist(q, b, "sqeuclidean") / (2 * eps), axis=1) @ b


def test_maps_match_dense_cross_and_source_self():
    rng = np.random.default_rng(51)
    a, b, q = (rng.normal(size=(n, 2)) for n in (25, 31, 13))
    eps = 0.5
    expected = dense_barycenter(a, b, q, eps)
    centered = q + expected - dense_barycenter(a, a, q, eps)
    for kernel_bytes in (0, 2**20):
        cross, debiased = SinkhornMap(a, b, tol=1e-8, kernel_bytes=kernel_bytes).fit(eps).maps(q)
        np.testing.assert_allclose(cross, expected, atol=1e-7)
        np.testing.assert_allclose(debiased, centered, atol=1e-7)


def test_debiasing_recovers_a_translation():
    rng = np.random.default_rng(4)
    a, q = rng.normal(size=(40, 2)), rng.normal(size=(20, 2))
    shift = np.array([8.5, -3])
    _, centered = SinkhornMap(a, a + shift, tol=1e-8).fit(0.3).maps(q)
    np.testing.assert_allclose(centered, q + shift, atol=1e-7)


def test_cv_splits_bootstrap_units_and_selects_control_minimum():
    rng = np.random.default_rng(6)
    ids = np.repeat(np.arange(24), [1, 2, 3] * 8)
    a, b = rng.normal(size=(2, len(ids), 2))
    side = halves(ids, rng)
    assert set(ids[side]).isdisjoint(ids[~side])
    selected, scores = select_fractions(a, b, ids, ids, True, seed=9)
    for method, fraction in selected.items():
        means = scores[scores.method == method].pivot(index="fraction", columns="fold", values="score")
        assert fraction == means.dropna().mean(axis=1).idxmin()


def test_sliced_w2_handles_unequal_fold_sizes():
    a = np.array([[0.0, 1.0], [2.0, 0.0], [3.0, 1.0]])
    b = np.repeat(a, 2, axis=0)
    assert sliced_w2(projections(a), projections(b)) == 0.0


def test_interval_scaling_and_known_coverage():
    draws = np.array([[0.0, 2.0], [2.0, 0.0]])
    np.testing.assert_allclose(interval_rows(np.zeros(2), draws, 0.25), [0.95, 0.95])
    rng = np.random.default_rng(24)
    a = rng.normal(size=(40, 2))
    shift = np.array([0.2, 0.1])
    result = inference(a, a + shift, a, a + shift, True, 30, 30, 2, 0, truth=np.zeros(2))
    intervals = [r for r in result["intervals"] if r["method"] == "Sinkhorn map"]
    assert len(intervals) == 4
    assert all(abs(r["estimate"]) < 0.003 and r["hi"] >= r["lo"] for r in intervals)


def test_control_cv_converges_for_shifted_convex_with_heavy_tails():
    a, b, _, _ = synthetic("convex-shifted", 300, 0)
    ids = np.arange(len(a))
    selected, scores = select_fractions(a, b, ids, ids, False, seed=0)
    for method, fraction in selected.items():
        valid = scores[(scores.method == method) & (scores.fraction == fraction)]
        assert len(valid) == 2 and np.isfinite(valid.score).all()
