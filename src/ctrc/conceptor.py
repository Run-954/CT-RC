"""Conceptor state-space projection and residual-gated soft switching.

Implements Section 2.3 (Eqs. 12-16, 20-23) and Section 4.2 spectral analysis
of the CT-RC paper.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np


def compute_conceptor(states: np.ndarray, aperture: float) -> np.ndarray:
    """Compute the analytical Conceptor projection matrix (Eq. 13).

        C = R (R + alpha^{-2} I)^{-1},   R = (1 / K) X^T X.
    """
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty states array, got {arr.shape}")
    if aperture <= 0:
        raise ValueError(f"aperture must be positive, got {aperture}")

    cov = (arr.T @ arr) / float(arr.shape[0])
    reg = float(aperture) ** (-2)
    eye = np.eye(cov.shape[0], dtype=np.float64)
    return cov @ np.linalg.inv(cov + reg * eye)


def conceptor_spectral_stats(conceptor: np.ndarray) -> dict[str, float | int]:
    """Compute effective dimensionality tr(C) and eigenvalue summary (Eq. 15, Sec. 4.2)."""
    c_sym = 0.5 * (conceptor + conceptor.T)
    evals = np.clip(np.linalg.eigvalsh(c_sym), 0.0, 1.0)
    d_eff = float(np.sum(evals))
    ambient = int(conceptor.shape[0])
    return {
        "ambient_dim": ambient,
        "d_eff_trace": d_eff,
        "d_eff_pct_of_D": 100.0 * d_eff / float(ambient),
        "n_eig_gt_0p5": int(np.sum(evals > 0.5)),
        "n_eig_gt_0p1": int(np.sum(evals > 0.1)),
        "frob_norm": float(np.linalg.norm(conceptor, "fro")),
    }


def frobenius_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Frobenius cosine similarity between two Conceptor matrices."""
    denom = float(np.linalg.norm(a, "fro") * np.linalg.norm(b, "fro"))
    return float(np.sum(a * b) / (denom + 1e-12))


def projection_residuals(
    states: np.ndarray,
    conceptors: Mapping[str, np.ndarray],
    *,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Compute normalized reconstruction residuals r_m(k) for each mode (Eq. 20).

        r_m(k) = ||X(k) - C_m X(k)||_2 / (||X(k)||_2 + eps)
    """
    arr = np.asarray(states, dtype=np.float64)
    denom = np.linalg.norm(arr, axis=1) + float(eps)
    out: Dict[str, np.ndarray] = {}
    for name, c_mat in conceptors.items():
        diff = arr - arr @ np.asarray(c_mat, dtype=np.float64).T
        out[name] = np.linalg.norm(diff, axis=1) / denom
    return out


def residual_softmax_gate(
    residuals_from: np.ndarray,
    residuals_to: np.ndarray,
    *,
    temperature: float = 1e-3,
    ema_rho: float = 0.02,
    monotonic: bool = True,
    shift: float = 0.0,
) -> np.ndarray:
    """Compute smoothed transition weight q(k) in [0, 1] from mode `from` to `to` (Eqs. 21-22).

    Parameters
    ----------
    residuals_from, residuals_to:
        Normalized projection residuals for the source and destination modes.
    temperature:
        Softmax temperature zeta (smaller -> sharper switching).
    ema_rho:
        Exponential moving average smoothing factor rho in (0, 1].
    monotonic:
        If True, applies cumulative maximum for unidirectional transitions.
    shift:
        Optional calibration bias subtracted from (r_from - r_to).
    """
    diff = (np.asarray(residuals_from, dtype=np.float64) - np.asarray(residuals_to, dtype=np.float64)) - float(shift)
    tau = max(float(temperature), 1e-8)
    z = np.clip(diff / tau, -40.0, 40.0)
    raw = 1.0 / (1.0 + np.exp(-z))

    smoothed = np.empty_like(raw)
    rho = float(ema_rho)
    for idx, val in enumerate(raw):
        smoothed[idx] = val if idx == 0 else (1.0 - rho) * smoothed[idx - 1] + rho * val
    return np.maximum.accumulate(smoothed) if monotonic else smoothed


def blend_projected_states(
    states: np.ndarray,
    conceptor_from: np.ndarray,
    conceptor_to: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Blend two Conceptor-projected state trajectories using soft weights q(k) (Eq. 23)."""
    arr = np.asarray(states, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    z_from = arr @ np.asarray(conceptor_from, dtype=np.float64).T
    z_to = arr @ np.asarray(conceptor_to, dtype=np.float64).T
    return (1.0 - w) * z_from + w * z_to


def pooled_conceptor(
    states_list: Sequence[np.ndarray],
    aperture: float,
) -> np.ndarray:
    """Compute the pooled multi-mode Conceptor from equal-weight mean covariance."""
    covs = [(s.T @ s) / float(s.shape[0]) for s in states_list]
    r_all = np.mean(covs, axis=0)
    reg = float(aperture) ** (-2)
    return r_all @ np.linalg.inv(r_all + reg * np.eye(r_all.shape[0], dtype=np.float64))
