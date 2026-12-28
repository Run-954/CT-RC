"""Source-prior closed-form ridge transfer and online RLS adaptation.

Implements Section 2.4 (Eqs. 26-30) and the Section 4.2 online RLS
recalibration formulation of the CT-RC paper.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def prior_ridge_update(
    states: np.ndarray,
    targets: np.ndarray,
    w_src: np.ndarray | None,
    b_src: np.ndarray | float | None,
    mu: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form source-prior regularized least-squares update (Eq. 29).

        min_{w, b} ||X w + b - y||_2^2 + mu ||w - w_src||_2^2

    The bias term b is intentionally unregularized (Lambda[-1, -1] = 0) to
    accommodate subject-specific baseline shifts stably.

    Returns
    -------
    coef:
        Adapted readout weights of shape [1, D].
    intercept:
        Adapted scalar bias of shape [1].
    """
    x_arr = np.asarray(states, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 1)
    if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for prior_ridge_update: states={x_arr.shape}, targets={y_arr.shape}"
        )

    ones = np.ones((x_arr.shape[0], 1), dtype=np.float64)
    xb = np.hstack([x_arr, ones])
    reg = float(mu) * np.eye(xb.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0

    lhs = xb.T @ xb + reg
    if w_src is None:
        rhs = xb.T @ y_arr
    else:
        w_arr = np.asarray(w_src, dtype=np.float64).reshape(-1, 1)
        b_scalar = float(np.asarray(b_src, dtype=np.float64).reshape(-1)[0])
        w0 = np.vstack([w_arr, np.array([[b_scalar]], dtype=np.float64)])
        rhs = xb.T @ y_arr + reg @ w0

    w_new = np.linalg.solve(lhs, rhs)
    return w_new[:-1, :].T, w_new[-1, :]


def rls_rank_one_update(
    w_aug: np.ndarray,
    p_inv: np.ndarray,
    x_sample: np.ndarray,
    y_sample: float,
    *,
    forgetting: float = 0.995,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-step Recursive Least Squares (RLS) update for online drift adaptation (Sec. 4.2).

    Parameters
    ----------
    w_aug:
        Augmented readout parameter vector [w; b] of shape [D + 1].
    p_inv:
        Inverse covariance matrix P = (X^T X + Lambda)^{-1} of shape [D + 1, D + 1].
    x_sample:
        Single Conceptor-projected state vector of shape [D].
    y_sample:
        Observed scalar target angle.
    forgetting:
        Exponential forgetting factor in (0, 1].
    """
    phi = np.append(np.asarray(x_sample, dtype=np.float64).ravel(), 1.0)
    w = np.asarray(w_aug, dtype=np.float64).ravel()
    p = np.asarray(p_inv, dtype=np.float64)
    lam = float(forgetting)

    p_phi = p @ phi
    denom = lam + float(phi @ p_phi)
    gain = p_phi / denom
    err = float(y_sample) - float(phi @ w)
    w_next = w + gain * err
    p_next = (p - np.outer(gain, p_phi)) / lam
    return w_next, p_next
