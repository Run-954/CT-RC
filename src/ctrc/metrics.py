"""Evaluation metrics for accuracy (Eqs. 32-33) and transition continuity (Sec. 3.4)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, skip_initial: int = 50) -> dict[str, float | int]:
    """Compute RMSE (Eq. 32) and R^2 (Eq. 33) after discarding warm-up steps."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if skip_initial > 0 and len(yt) > skip_initial:
        yt = yt[skip_initial:]
        yp = yp[skip_initial:]
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": float(r2_score(yt, yp)),
        "n_eval": int(len(yt)),
    }


def compute_nrmse_pct(y_true_deg: np.ndarray, y_pred_deg: np.ndarray) -> dict[str, float]:
    """Compute RMSE (deg), ROM-normalized NRMSE (%), R^2, and ROM (deg)."""
    yt = np.asarray(y_true_deg, dtype=np.float64).ravel()
    yp = np.asarray(y_pred_deg, dtype=np.float64).ravel()
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    rom = float(np.max(yt) - np.min(yt))
    nrmse = float(100.0 * rmse / (rom + 1e-6))
    ss_res = float(np.sum((yp - yt) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-8))
    return {"rmse_deg": rmse, "nrmse_pct": nrmse, "r2": r2, "rom_deg": rom}


def compute_continuity_metrics(
    y_true_norm: np.ndarray,
    y_pred_norm: np.ndarray,
    bout_lengths: Sequence[int],
    switch_offsets: Sequence[int],
    y_range_deg: float,
    *,
    sample_rate: float = 200.0,
    window: int = 20,
) -> dict[str, float]:
    """Compute physical-unit accuracy and transition continuity metrics (Sec. 3.4).

    Metrics:
      - overall_RMSE_deg, overall_R2, pre_RMSE_deg, post_RMSE_deg
      - boundary_jump_deg: |y_hat(k_sw) - y_hat(k_sw - 1)| averaged over transitions
      - rms_jerk_pm20_deg_s3: RMS 3rd finite-difference derivative over +-window samples
      - local_smoothness_deg: mean |diff(y_hat)| over +-window samples
    """
    yt = np.asarray(y_true_norm, dtype=np.float64).ravel() * float(y_range_deg)
    yp = np.asarray(y_pred_norm, dtype=np.float64).ravel() * float(y_range_deg)
    dt = 1.0 / float(sample_rate)

    overall_rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    overall_r2 = float(1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - np.mean(yt)) ** 2))

    pre_t, pre_p, post_t, post_p, pm_t, pm_p = [], [], [], [], [], []
    jumps, smooths, jerks = [], [], []
    cursor = 0
    for length, sw_rel in zip(bout_lengths, switch_offsets):
        sw_i = cursor + int(sw_rel)
        pre_t.append(yt[cursor:sw_i])
        pre_p.append(yp[cursor:sw_i])
        post_t.append(yt[sw_i : cursor + length])
        post_p.append(yp[sw_i : cursor + length])

        lo = max(cursor, sw_i - window)
        hi = min(cursor + length, sw_i + window)
        pm_t.append(yt[lo:hi])
        pm_p.append(yp[lo:hi])

        jumps.append(abs(float(yp[sw_i] - yp[sw_i - 1])))
        smooths.append(float(np.mean(np.abs(np.diff(yp[lo : hi + 1])))))
        seg = yp[lo : min(cursor + length, sw_i + window + 1)]
        if len(seg) >= 4:
            d3 = np.diff(seg, n=3) / (dt**3)
            jerks.append(float(np.sqrt(np.mean(d3**2))))
        cursor += int(length)

    return {
        "overall_RMSE_deg": overall_rmse,
        "overall_R2": overall_r2,
        "pre_RMSE_deg": float(np.sqrt(np.mean((np.concatenate(pre_t) - np.concatenate(pre_p)) ** 2))),
        "post_RMSE_deg": float(np.sqrt(np.mean((np.concatenate(post_t) - np.concatenate(post_p)) ** 2))),
        "boundary_pm20_RMSE_deg": float(np.sqrt(np.mean((np.concatenate(pm_t) - np.concatenate(pm_p)) ** 2))),
        "boundary_jump_deg": float(np.mean(jumps)),
        "local_smoothness_deg": float(np.mean(smooths)),
        "rms_jerk_pm20_deg_s3": float(np.mean(jerks)),
    }
