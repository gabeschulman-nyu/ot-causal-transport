import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ottransport.cic import Ctx, _exact_ot_map, _location
from ottransport.gp import _predict, gp_smoothed_ot, paired_gp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gp_trial


def test_predict_scales_training_only_and_returns_finite_coordinates(monkeypatch):
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(12)
    X = rng.normal(size=(25, 2))
    Y = np.column_stack([X[:, 0] ** 2, X[:, 0] + X[:, 1]])
    Q = rng.normal(size=(4, 2))
    fit = StandardScaler.fit
    seen = []
    def training_fit(self, values, *args, **kwargs):
        np.testing.assert_array_equal(values, X)
        seen.append(values)
        return fit(self, values, *args, **kwargs)
    monkeypatch.setattr(StandardScaler, "fit", training_fit)
    pred = _predict(X, Y, Q, seed=0)
    assert pred.shape == (4, 2) and np.isfinite(pred).all()
    # An unrelated extreme query must not affect scaling or predictions at Q.
    expanded = _predict(X, Y, np.vstack([Q, [1e9, -1e9]]), seed=0)
    np.testing.assert_allclose(pred, expanded[:4], rtol=1e-12, atol=1e-12)
    assert len(seen) == 2


def test_smoothed_ot_uses_displacements_and_ctx_units(monkeypatch):
    rng = np.random.default_rng(4)
    def frame(y):
        return pd.DataFrame(y, columns=["a", "b"]).assign(one=1.0)
    source = rng.normal(size=(15, 2))
    c = Ctx(frame(source), frame(source * [2, 3] + 4),
            frame(source[:3] + 0.2), ["a", "b"], ["one"])
    r0, r1, rt, mt = _location(c)
    def predict(X, Y, Q, seed):
        np.testing.assert_allclose(X, r0)
        np.testing.assert_allclose(Y, _exact_ot_map(r0, r1) - r0)
        np.testing.assert_allclose(Q, rt)
        assert seed == 9
        return np.full_like(Q, 0.7)
    monkeypatch.setattr("ottransport.gp._predict", predict)
    np.testing.assert_allclose(gp_smoothed_ot(c, seed=9), c.out(mt + rt + 0.7))


def test_paired_gp_preserves_store_pairs_and_ignores_target_outcomes():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(35, 2))
    pa = pd.DataFrame(X, columns=["empft", "emppt"]).assign(nj=0)
    pa[["empft2", "emppt2"]] = 3 + X[:, ::-1]
    target = pa.iloc[:5].assign(nj=1, empft2=1e9, emppt2=-1e9)
    pred = paired_gp(pa, target)
    assert np.sqrt(np.mean((pred - (3 + X[:5, ::-1])) ** 2)) < 0.2
    np.testing.assert_allclose(pred, paired_gp(pa.sample(frac=1, random_state=8), target))
    np.testing.assert_array_equal(pred, paired_gp(pa, target.drop(columns=["empft2", "emppt2"])))
    with pytest.raises(ValueError, match="Pennsylvania"):
        paired_gp(target, target)


@pytest.mark.parametrize("method", ["GP-smoothed OT", "paired GP"])
def test_loo_removes_both_waves_before_training(monkeypatch, method):
    pa = pd.DataFrame(dict(sheet=[10, 20, 30], nj=0, empft=[1, 2, 3], emppt=[4, 5, 6],
                           empft2=[11, 12, 13], emppt2=[14, 15, 16]), index=[4, 7, 9])
    seen = []
    def predict(train, target, name, seed):
        held = target.sheet.iloc[0]
        assert held not in train.sheet.to_list()
        assert len(train) == 2 and name == method and seed == 7
        seen.append(held)
        return target[["empft2", "emppt2"]].to_numpy()
    monkeypatch.setattr(gp_trial, "card_prediction", predict)
    np.testing.assert_array_equal(gp_trial.pa_loo(pa, method, 7), pa[["empft2", "emppt2"]])
    assert seen == [10, 20, 30]


@pytest.mark.parametrize("setting", ["bivariate", "convex", "convex-shifted"])
def test_simulation_pilot_metrics_are_finite_and_repeatable(setting):
    pytest.importorskip("torch")
    a = gp_trial.simulation(20, 3, 0.03, setting=setting)
    b = gp_trial.simulation(20, 3, 0.03, setting=setting)
    assert [r["method"] for r in a] == ["OT map", "entropic map", "GP-smoothed OT"]
    for first, second in zip(a, b):
        assert first["experiment"] == setting
        for metric in ("w2_ratio", "unit_error", "ecdf_mad"):
            assert np.isfinite(first[metric])
            assert first[metric] == second[metric]


@pytest.mark.parametrize("setting", ["bivariate", "convex", "convex-shifted"])
def test_methods_receive_the_same_generated_samples(monkeypatch, setting):
    expected = gp_trial.simulate(setting, 2, np.random.default_rng(5), n=12)
    seen = []
    def estimator(c, **kwargs):
        for frame, values in zip((c.Sc, c.St, c.Tc), expected[:3]):
            np.testing.assert_array_equal(frame[gp_trial.YCOLS].to_numpy(), values)
        seen.append(kwargs)
        return expected[2].copy()
    for name in ("ot_map", "entropic", "gp_smoothed_ot"):
        monkeypatch.setattr(gp_trial, name, estimator)
    gp_trial.simulation(12, 5, 0.03, setting=setting)
    assert len(seen) == 3
    assert seen[1]["eps"] == 0.03 * np.trace(np.cov(expected[0].T))


@pytest.mark.parametrize("fixed", [False, True])
def test_synthetic_only_cli_skips_card_and_preserves_csv(monkeypatch, tmp_path, fixed):
    pytest.importorskip("torch")
    def unexpected_card(seed):
        pytest.fail("synthetic-only must not run Card–Krueger")
    monkeypatch.setattr(gp_trial, "card_trial", unexpected_card)
    argv = ["gp_trial.py", "--setting", "convex-shifted", "--synthetic-only",
            "--n", "12", "--out", str(tmp_path)]
    if fixed:
        argv.append("--fixed-nonlinear-map")
    monkeypatch.setattr(sys, "argv", argv)
    gp_trial.main()
    result = pd.read_csv(tmp_path / "results.csv")
    assert len(result) == 3 and set(result.experiment) == {"convex-shifted"}
    assert result.ate_ft.isna().all() and result.pa_loo_error.isna().all()
    assert (result.eps_fraction == 0.03).all()
    assert result.source_sha256.notna().all() and result.sklearn_version.notna().all()
    assert (result.fixed_nonlinear_map == fixed).all()
    assert (result.map_config == ("fixed_pairs:[[0,1],[1,0]]" if fixed else "random_pairs")).all()


@pytest.mark.parametrize("setting", ["convex", "convex-shifted"])
def test_fixed_map_matches_the_same_nonconstant_gradient_across_seeds(setting):
    def gradient(u):
        a, b = u[:, 0], u[:, 1]
        return np.column_stack([2 * a / b - b ** 2 / a ** 2,
                                2 * b / a - a ** 2 / b ** 2])
    for seed in (0, 4, 10):  # includes seeds whose original random maps were constant
        _, y1, yt, truth = gp_trial.simulate(setting, 2, np.random.default_rng(seed), n=40,
                                           pairs=[(0, 1), (1, 0)])
        np.testing.assert_allclose(truth, gradient(yt))
        assert (np.ptp(truth, axis=0) > 0).all()
        assert (np.ptp(y1, axis=0) > 0).all()


@pytest.mark.parametrize("setting", ["convex", "convex-shifted"])
@pytest.mark.parametrize("seed", [4, 10])
def test_fixed_map_pilot_metrics_are_finite(setting, seed):
    pytest.importorskip("torch")
    rows = gp_trial.simulation(40, seed, 0.03, setting=setting, fixed_nonlinear_map=True)
    assert len(rows) == 3
    assert np.isfinite(pd.DataFrame(rows)[["w2_ratio", "unit_error", "ecdf_mad"]]).all().all()


def test_default_random_generator_is_unchanged():
    rng = np.random.default_rng(3)
    pairs = rng.integers(0, 2, size=(2, 2))
    explicit = gp_trial.simulate("convex", 2, rng, n=20, pairs=pairs)
    default = gp_trial.simulate("convex", 2, np.random.default_rng(3), n=20)
    for a, b in zip(explicit, default):
        np.testing.assert_array_equal(a, b)


def test_fixed_map_rejects_bivariate_cli(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gp_trial.py", "--fixed-nonlinear-map"])
    with pytest.raises(SystemExit) as error:
        gp_trial.main()
    assert error.value.code == 2
