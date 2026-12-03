import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ottransport.mixed import Decoder, OutcomeEmbedding, Ranks, fit_embedded_flow, ot_match, simplex  # noqa: E402

KINDS = ["ordered", "ranked", "ordered", "categorical"]
WORK = (0, [1, 2], [2])


def rows(n=4000, seed=0):
    """Hours (0 for a third, else 40 for half the workers), earnings, weeks (0 iff not working) and insurance."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    work = rng.random(n) > 1 / 3
    hours = np.where(rng.random(n) < 0.5, 40, np.clip(np.rint(40 + 8 * rng.standard_normal(n)), 1, 99)) * work
    earn = np.round(np.exp(10 + 0.5 * x + 0.3 * rng.standard_normal(n)), -2) * work
    weeks = np.where(work, rng.integers(1, 7, n), 0)
    ins = np.where(x > 0.8, 2, np.where(x < -0.8, 0, rng.integers(0, 3, n)))
    return np.column_stack([hours, earn, weeks, ins]).astype(float), x[:, None]


def test_simplex_has_unit_edges():
    v = simplex(4)
    d = np.linalg.norm(v[:, None] - v[None], axis=-1)
    assert v.shape == (4, 3) and np.allclose(d[~np.eye(4, dtype=bool)], 1)


def test_ranks_give_each_level_its_share_of_the_normal_scale():
    y = np.r_[np.zeros(500), np.full(300, 40.0), np.arange(41.0, 241)]
    r = Ranks(y)
    z = r.embed(y, np.random.default_rng(0))
    assert abs(np.mean(z[:500]) + 0.674) < 0.05  # midpoint of the bottom half of the scale: Phi^-1(0.25)
    assert np.mean(r.lookup(z[500:800]) == 40) > 0.9
    assert np.mean(r.lookup(z[800:]) == y[800:]) > 0.8  # single rows: the noise spills into a neighbour 8% of the time


def test_decoder_recovers_levels_and_keeps_work_consistent():
    Y, x = rows()
    c = OutcomeEmbedding(Y, KINDS, work=WORK)
    assert c.slices[3] == slice(3, 5) and c.heads == [0, 2, 3]
    dec = Decoder(c, Y, x, steps=300, batch=1024, lr=3e-3)
    out = c.decode(c.encode(Y, np.random.default_rng(2)), dec, x, np.random.default_rng(3))
    off = out[:, 0] == 0
    assert np.all(out[off, 1] == 0) and np.all(out[off, 2] == 0) and np.all(out[~off, 2] > 0)
    assert abs(off.mean() - np.mean(Y[:, 0] == 0)) < 0.03
    assert abs(np.mean(out[:, 0] == 40) - np.mean(Y[:, 0] == 40)) < 0.05
    assert np.mean(out[:, 3] == Y[:, 3]) > 0.8
    both = (Y[:, 0] > 0) & ~off
    assert np.corrcoef(np.log(out[both, 1] + 1), np.log(Y[both, 1] + 1))[0, 1] > 0.95


def test_flow_fits_and_moves_toward_the_second_period():
    torch.manual_seed(0)
    Y0, x0 = rows(2000, 1)
    Y1, x1 = rows(2000, 2)
    Y1[:, 0] = np.where(Y1[:, 0] == 40, 45, Y1[:, 0])
    c = OutcomeEmbedding(np.r_[Y0, Y1], KINDS, work=WORK)
    b = np.zeros(2000, int)
    fit, _ = fit_embedded_flow(Y0, x0, b, Y1, x1, b, embed=c.encode, steps=200, groups=1, batch=256, width=64, depth=2)
    z0 = c.encode(Y0, np.random.default_rng(5))
    L = fit.transport(z0, x0)
    assert L.shape == z0.shape and np.mean(L[:, 0]) > np.mean(z0[:, 0])


def test_ot_match_follows_a_shift():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((200, 2))
    B = A[rng.permutation(200)] + 0.01
    j = ot_match(A, B, A[:20])
    assert np.allclose(B[j], A[:20] + 0.01)
