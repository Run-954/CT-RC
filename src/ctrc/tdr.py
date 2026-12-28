"""Mackey-Glass Time-Delayed Reservoir (TDR) with optional Numba acceleration.

Implements Section 2.2 (Eqs. 1-7) of the CT-RC paper:
    dX/dt = -alpha * X(t) + f(X(t - tau), J(t))
with Mackey-Glass nonlinearity f(z) = eta * z / (1 + z^2) (order p = 2)
and N uniformly spaced virtual nodes with interval theta = tau / N.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - fallback when numba is unavailable
    njit = None


def _calc_channel_states_py(
    projected: np.ndarray,
    eta: float,
    gamma: float,
    alpha: float,
    theta: float,
    warmup: int = 50,
) -> np.ndarray:
    """Propagate a single channel's masked input through the delay-line reservoir."""
    cycles, n_nodes = projected.shape
    decay = np.empty(n_nodes, dtype=np.float64)
    for j in range(n_nodes):
        decay[j] = np.exp(-alpha * theta * (j + 1))
    kx = decay[0]
    scale_v = (1.0 - kx) / alpha

    reservoir = np.zeros((warmup + cycles, n_nodes), dtype=np.float64)
    vn = np.zeros(n_nodes, dtype=np.float64)
    phi_prev = 0.0

    for idx in range(warmup, warmup + cycles):
        p_idx = idx - warmup
        for j in range(n_nodes):
            tot = reservoir[idx - 1, j] + projected[p_idx, j] * gamma
            resp = eta * (tot / (1.0 + tot * tot))
            if j == 0:
                vn[0] = resp
            else:
                vn[j] = kx * vn[j - 1] + resp
        for j in range(n_nodes):
            reservoir[idx, j] = decay[j] * phi_prev + vn[j] * scale_v
        phi_prev = reservoir[idx, n_nodes - 1]

    return reservoir[warmup:]


def _states_multichannel_py(
    emg_trial: np.ndarray,
    masks: np.ndarray,
    eta: float,
    gamma: float,
    alpha: float,
    theta: float,
    warmup: int = 50,
) -> np.ndarray:
    """Compute concatenated multichannel reservoir states [T, C * N]."""
    t_len, n_channels = emg_trial.shape
    n_nodes = masks.shape[2]
    out = np.empty((t_len, n_channels * n_nodes), dtype=np.float64)

    for ch in range(n_channels):
        projected = np.empty((t_len, n_nodes), dtype=np.float64)
        for t in range(t_len):
            val = emg_trial[t, ch]
            for j in range(n_nodes):
                projected[t, j] = val * masks[ch, 0, j]
        states = _calc_channel_states(projected, eta, gamma, alpha, theta, warmup)
        out[:, ch * n_nodes : (ch + 1) * n_nodes] = states
    return out


if njit is not None:
    _calc_channel_states = njit(cache=False)(_calc_channel_states_py)
    _states_multichannel = njit(cache=False)(_states_multichannel_py)
else:  # pragma: no cover
    _calc_channel_states = _calc_channel_states_py
    _states_multichannel = _states_multichannel_py


def generate_channel_masks(
    n_channels: int,
    n_nodes_per_channel: int,
    *,
    mask_scale: float = 0.1,
    seed: int | None = None,
    use_global_rng: bool = False,
) -> np.ndarray:
    """Generate uniform random mask tensor of shape [n_channels, 1, n_nodes_per_channel].

    Parameters
    ----------
    n_channels:
        Number of sEMG input channels (12 for Gait120, 11 for Camargo, 4 for Amputee).
    n_nodes_per_channel:
        Number of virtual nodes N per channel (90 for Gait120/Camargo, 270 for Amputee).
    mask_scale:
        Amplitude scaling applied to U(-1, 1) masks (default 0.1).
    seed:
        Optional seed for a local `np.random.RandomState` (ignored if `use_global_rng=True`).
    use_global_rng:
        If True, draws sequentially from `np.random.uniform`, matching exact Gait120
        `EMGPredictionSystem` initialization order after `set_global_seed`.
    """
    if use_global_rng:
        masks = [
            np.random.uniform(-1.0, 1.0, (1, n_nodes_per_channel)) * mask_scale
            for _ in range(n_channels)
        ]
        return np.stack(masks, axis=0).astype(np.float64)

    rng = np.random.RandomState(seed)
    masks = [
        rng.uniform(-1.0, 1.0, (1, n_nodes_per_channel)) * mask_scale
        for _ in range(n_channels)
    ]
    return np.stack(masks, axis=0).astype(np.float64)


@dataclass
class TimeDelayedReservoir:
    """Multichannel Mackey-Glass Time-Delayed Reservoir (TDR).

    Default dynamics match the paper (Section 4.1):
        alpha = 0.9, theta = 0.8, eta = 0.9, gamma = 0.45, p = 2, warmup = 50.
    """

    n_channels: int
    n_nodes_per_channel: int = 90
    eta: float = 0.9
    gamma: float = 0.45
    alpha: float = 0.9
    theta: float = 0.8
    warmup: int = 50
    mask_scale: float = 0.1
    seed: int | None = 42
    use_global_rng: bool = False
    masks: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.masks is None:
            self.masks = generate_channel_masks(
                self.n_channels,
                self.n_nodes_per_channel,
                mask_scale=self.mask_scale,
                seed=self.seed,
                use_global_rng=self.use_global_rng,
            )
        else:
            arr = np.asarray(self.masks, dtype=np.float64)
            expected = (self.n_channels, 1, self.n_nodes_per_channel)
            if arr.shape != expected:
                raise ValueError(f"Expected masks shape {expected}, got {arr.shape}")
            self.masks = np.ascontiguousarray(arr)

    @property
    def state_dim(self) -> int:
        return int(self.n_channels * self.n_nodes_per_channel)

    def transform_trial(self, emg_trial: np.ndarray) -> np.ndarray:
        """Transform one sEMG trial of shape [T, C] into reservoir states [T, C * N]."""
        arr = np.ascontiguousarray(emg_trial, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected emg_trial shape [T, {self.n_channels}], got {arr.shape}"
            )
        return _states_multichannel(
            arr,
            self.masks,
            float(self.eta),
            float(self.gamma),
            float(self.alpha),
            float(self.theta),
            int(self.warmup),
        )

    def transform_batch(
        self,
        emg_segments: Sequence[np.ndarray],
        *,
        skip_initial: int = 0,
    ) -> np.ndarray:
        """Transform a list/array of sEMG trials and vertically stack states."""
        if len(emg_segments) == 0:
            raise ValueError("emg_segments must not be empty")
        chunks = []
        for seg in emg_segments:
            st = self.transform_trial(seg)
            if skip_initial > 0:
                st = st[skip_initial:]
            chunks.append(st)
        return np.vstack(chunks)
