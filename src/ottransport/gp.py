"""Small-sample GP pilots, with fixed kernels and training-only scaling."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

from ottransport.cic import Ctx, _exact_ot_map, _location


def _predict(X, Y, Q, seed):
    """Independent coordinate GPs; noise variance 0.1 in normalized output units.

    Fit scaling on X alone, then regress each column of Y on X and predict at Q.
    Length scales are one training standard deviation; outputs are normalized.
    Kernel settings are fixed, with no hyperparameter search or optimizer.
    """
    scaler = StandardScaler().fit(X)
    X, Q = scaler.transform(X), scaler.transform(Q)
    return np.column_stack([
        GaussianProcessRegressor(
            kernel=RBF(1.0, length_scale_bounds="fixed")
            + WhiteKernel(0.1, noise_level_bounds="fixed"),
            optimizer=None, normalize_y=True, random_state=seed,
        ).fit(X, Y[:, j]).predict(Q)
        for j in range(Y.shape[1])
    ])


def gp_smoothed_ot(c: Ctx, seed=0):
    """Fit d(r0) = OT(r0) - r0 on control-period residuals, then predict at rt.

    Ctx supplies location adjustment and output units. Only source controls
    train the displacement GP; target counterfactuals are never used. This
    assumes the control transport also describes untreated target evolution.
    """
    r0, r1, rt, mt = _location(c)
    displacement = _exact_ot_map(r0, r1) - r0
    return c.out(mt + rt + _predict(r0, displacement, rt, seed))


def paired_gp(pa, target, seed=0):
    """Predict wave 2 from wave 1 using genuine matched PA restaurant rows.

    Inputs are original Card–Krueger loader frames, not arbitrarily paired Ctx
    arms. Target wave-2 columns are never read. Returns employee counts (FT, PT).
    This estimates E[PA wave 2 | wave 1]; causal use in NJ additionally assumes
    that this conditional untreated-outcome model transfers across states.
    """
    if not (pa.nj == 0).all():
        raise ValueError("paired_gp training rows must all be Pennsylvania stores")
    return _predict(pa[["empft", "emppt"]].to_numpy(),
                    pa[["empft2", "emppt2"]].to_numpy(),
                    target[["empft", "emppt"]].to_numpy(), seed)
