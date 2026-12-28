"""Run R4 Camargo continuous level-walking -> slope-descent transition evaluation (Section 3.4, Fig. 5).

Uses 100 Hz down-sampled sEMG (stride=2 from 200 Hz) and transfers Gait120 hyperparameters
(alpha=0.9, theta=0.8, N=90, eta=0.9, gamma=0.45, aperture=68.22, mu=0.129) directly with
zero target-subject re-tuning. Predictions are linearly interpolated back to 200 Hz for
apples-to-apples comparison against hard-switched adapted TDR and LSTM-FT.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import Ridge

from ctrc import (
    TimeDelayedReservoir,
    blend_projected_states,
    compute_conceptor,
    compute_continuity_metrics,
    prior_ridge_update,
    projection_residuals,
    residual_softmax_gate,
)
from ctrc.utils import save_json

from .data import (
    PHASES,
    SOURCE_SUBJECTS,
    TARGET_SUBJECT,
    Bout,
    build_walk_descent_bouts,
    normalize_bouts_from_source,
    resolve_camargo_cache,
)

# Direct transfer of Gait120 validation-selected hyperparameters (zero retuning)
CAMARGO_CFG = {
    "n_channels": 11,
    "n_nodes_per_channel": 90,
    "alpha": 0.9,
    "theta": 0.8,
    "eta": 0.9,
    "gamma": 0.45,
    "aperture": 68.2190320772197,
    "lambda_src": 1e-3,
    "mu": 0.12915496650148828,
    "temperature": 1e-3,
    "ema_rho": 0.02,
    "stride": 2,  # 200 Hz -> 100 Hz
    "seed": 42 + 90,
}


def _upsample_to_200hz(pred_ds: np.ndarray, target_len: int, stride: int) -> np.ndarray:
    if stride == 1:
        return pred_ds.reshape(-1, 1)
    idx_ds = np.arange(0, target_len, stride, dtype=np.float64)
    idx_full = np.arange(target_len, dtype=np.float64)
    return np.interp(idx_full, idx_ds[: len(pred_ds)], pred_ds.ravel()).reshape(-1, 1)


def _states_phase(bouts: List[Bout], phase: str, res: TimeDelayedReservoir, stride: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for b in bouts:
        s, e = b.offsets[phase]
        xs.append(res.transform_trial(b.x[s:e:stride, :]))
        ys.append(b.y[s:e:stride, :])
    return np.vstack(xs), np.vstack(ys)


def run_camargo_transition(cache_dir: Path, output_dir: Path) -> Dict:
    raw = {s: build_walk_descent_bouts(cache_dir / s, n_channels=CAMARGO_CFG["n_channels"]) for s in SOURCE_SUBJECTS + [TARGET_SUBJECT]}
    source_bouts = [b for s in SOURCE_SUBJECTS for b in raw[s]]
    target_bouts = raw[TARGET_SUBJECT]
    y_range_deg = normalize_bouts_from_source(source_bouts, target_bouts)

    # Chronological 30% calibration (3 bouts) / 70% test (7 bouts) on AB06
    ft_bouts = target_bouts[:3]
    test_bouts = target_bouts[3:]
    y_true = np.vstack([b.y for b in test_bouts]).reshape(-1)
    bout_lengths = [len(b.x) for b in test_bouts]
    switch_offsets = [b.offsets["rampdescent"][0] for b in test_bouts]

    res = TimeDelayedReservoir(
        n_channels=CAMARGO_CFG["n_channels"],
        n_nodes_per_channel=CAMARGO_CFG["n_nodes_per_channel"],
        eta=CAMARGO_CFG["eta"],
        gamma=CAMARGO_CFG["gamma"],
        alpha=CAMARGO_CFG["alpha"],
        theta=CAMARGO_CFG["theta"],
        seed=CAMARGO_CFG["seed"],
    )
    stride = CAMARGO_CFG["stride"]

    # 1. Hard-switched adapted TDR at 100 Hz
    adapted_tdr = {}
    for ph in PHASES:
        ss, sy = _states_phase(source_bouts, ph, res, stride)
        r = Ridge(alpha=CAMARGO_CFG["lambda_src"]).fit(ss, sy)
        fs, fy = _states_phase(ft_bouts, ph, res, stride)
        adapted_tdr[ph] = prior_ridge_update(fs, fy, r.coef_, r.intercept_, CAMARGO_CFG["mu"])

    tdr_parts = []
    for b in test_bouts:
        for ph in PHASES:
            s, e = b.offsets[ph]
            st = res.transform_trial(b.x[s:e:stride, :])
            coef, intercept = adapted_tdr[ph]
            tdr_parts.append(_upsample_to_200hz(st @ coef.T + intercept, e - s, stride))
    y_pred_tdr = np.vstack(tdr_parts).reshape(-1)

    # 2. Residual-gated CT-RC at 100 Hz
    src_st, src_y = {}, {}
    for ph in PHASES:
        src_st[ph], src_y[ph] = _states_phase(source_bouts, ph, res, stride)
    conceptors = {ph: compute_conceptor(src_st[ph], CAMARGO_CFG["aperture"]) for ph in PHASES}
    z_src = np.vstack([src_st[ph] @ conceptors[ph].T for ph in PHASES])
    y_src = np.vstack([src_y[ph] for ph in PHASES])
    src_ridge = Ridge(alpha=CAMARGO_CFG["lambda_src"]).fit(z_src, y_src)

    z_ft, y_ft = [], []
    for b in ft_bouts:
        st = res.transform_trial(b.x[::stride, :])
        residuals = projection_residuals(st, conceptors)
        w = residual_softmax_gate(
            residuals["walk_rampdescent"],
            residuals["rampdescent"],
            temperature=CAMARGO_CFG["temperature"],
            ema_rho=CAMARGO_CFG["ema_rho"],
            monotonic=True,
        )
        z_ft.append(blend_projected_states(st, conceptors["walk_rampdescent"], conceptors["rampdescent"], w))
        y_ft.append(b.y[::stride, :])
    coef_ct, int_ct = prior_ridge_update(np.vstack(z_ft), np.vstack(y_ft), src_ridge.coef_, src_ridge.intercept_, CAMARGO_CFG["mu"])

    ct_parts = []
    for b in test_bouts:
        st = res.transform_trial(b.x[::stride, :])
        residuals = projection_residuals(st, conceptors)
        w = residual_softmax_gate(
            residuals["walk_rampdescent"],
            residuals["rampdescent"],
            temperature=CAMARGO_CFG["temperature"],
            ema_rho=CAMARGO_CFG["ema_rho"],
            monotonic=True,
        )
        z_te = blend_projected_states(st, conceptors["walk_rampdescent"], conceptors["rampdescent"], w)
        ct_parts.append(_upsample_to_200hz(z_te @ coef_ct.T + int_ct, len(b.x), stride))
    y_pred_ctrc = np.vstack(ct_parts).reshape(-1)

    m_tdr = compute_continuity_metrics(y_true, y_pred_tdr, bout_lengths, switch_offsets, y_range_deg)
    m_ctrc = compute_continuity_metrics(y_true, y_pred_ctrc, bout_lengths, switch_offsets, y_range_deg)

    # Global switch indices across concatenated test bouts
    sw_indices = []
    cursor = 0
    for length, sw_rel in zip(bout_lengths, switch_offsets):
        sw_indices.append(cursor + sw_rel)
        cursor += length

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "camargo_transition_predictions.npz",
        y_true=y_true,
        y_pred_tdr=y_pred_tdr,
        y_pred_ctrc=y_pred_ctrc,
        switch_indices=np.asarray(sw_indices, dtype=np.int64),
        y_range_deg=np.array([y_range_deg], dtype=np.float64),
    )
    summary = {
        "y_range_deg": y_range_deg,
        "config": CAMARGO_CFG,
        "models": {"TDR": m_tdr, "CT-RC": m_ctrc},
        "reductions_vs_TDR": {
            "boundary_jump_pct": (1.0 - m_ctrc["boundary_jump_deg"] / m_tdr["boundary_jump_deg"]) * 100.0,
            "rms_jerk_pm20_pct": (1.0 - m_ctrc["rms_jerk_pm20_deg_s3"] / m_tdr["rms_jerk_pm20_deg_s3"]) * 100.0,
        },
    }
    save_json(output_dir / "camargo_transition_metrics.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Camargo 100 Hz continuous transition experiment (Section 3.4).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Path to exported Camargo CSV cache (AB06-AB09)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/camargo_transition"))
    args = parser.parse_args()

    res = run_camargo_transition(resolve_camargo_cache(args.cache_dir), args.output_dir)
    for name, m in res["models"].items():
        print(
            f"{name:6s} | RMSE={m['overall_RMSE_deg']:.2f} deg (R^2={m['overall_R2']:.3f}) | "
            f"Jump={m['boundary_jump_deg']:.2f} deg | Jerk={m['rms_jerk_pm20_deg_s3']/1e7:.2f}e7 deg/s^3"
        )


if __name__ == "__main__":
    main()
