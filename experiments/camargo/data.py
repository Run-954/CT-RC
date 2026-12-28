"""Camargo continuous transition data preprocessing and bout extraction (Section 3.4)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

PHASES = ["walk_rampdescent", "rampdescent"]
SOURCE_SUBJECTS = ["AB07", "AB08", "AB09"]
TARGET_SUBJECT = "AB06"


@dataclass
class Bout:
    trial_id: str
    side: str
    start_time: float
    switch_time: float
    end_time: float
    x: np.ndarray
    y: np.ndarray
    offsets: Dict[str, Tuple[int, int]]


def resolve_camargo_cache(cli_path: str | Path | None = None) -> Path:
    raw = str(cli_path) if cli_path is not None else os.environ.get("CAMARGO_CACHE_ROOT", "")
    if not raw:
        raise ValueError(
            "Camargo CSV cache root not specified. Pass --cache-dir or set CAMARGO_CACHE_ROOT "
            "(export raw .mat files first via experiments/camargo/matlab/export_camargo_subjects.m)."
        )
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Camargo cache directory does not exist: {path}")
    return path


def _condition_key(trial_id: str) -> Tuple[str, str, str]:
    parts = trial_id.split("_")
    incline = parts[1] if len(parts) >= 2 else ""
    side = parts[2] if len(parts) >= 3 else "r"
    rep = "_".join(parts[3:]) if len(parts) >= 4 else ""
    return incline, side, rep


def _infer_side(trial_id: str) -> str:
    parts = trial_id.split("_")
    return parts[2] if len(parts) >= 3 and parts[2] in {"l", "r"} else "r"


def _choose_knee_column(ik_df: pd.DataFrame, side: str, knee_side: str = "right") -> str:
    preferred = "knee_angle_r" if knee_side == "right" else f"knee_angle_{side}"
    if preferred in ik_df.columns:
        return preferred
    side_col = f"knee_angle_{side}"
    if side_col in ik_df.columns:
        return side_col
    candidates = [c for c in ik_df.columns if "knee" in c.lower() and c != "Header"]
    if not candidates:
        raise KeyError(f"No knee angle column found in IK CSV: {list(ik_df.columns)}")
    return candidates[0]


def _estimate_fs(header: np.ndarray) -> float:
    dt = np.diff(np.asarray(header, dtype=np.float64))
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        raise ValueError("Cannot estimate sample rate from Header column.")
    return float(1.0 / np.median(dt))


def _moving_average_1d(x: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1:
        return np.asarray(x, dtype=np.float32).reshape(-1, 1)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    padded = np.pad(np.asarray(x, dtype=np.float64).reshape(-1), (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid").reshape(-1, 1).astype(np.float32)


def _hampel_filter_py(x: np.ndarray, window: int = 250, n_sigmas: float = 3.0) -> np.ndarray:
    half = max(1, window // 2)
    n_samples, n_ch = x.shape
    out = x.copy()
    scale = 1.4826
    for ch in range(n_ch):
        for i in range(n_samples):
            lo = 0 if i < half else i - half
            hi = n_samples if i + half + 1 > n_samples else i + half + 1
            seg = x[lo:hi, ch]
            med = np.median(seg)
            mad = scale * np.median(np.abs(seg - med))
            if mad > 1e-12 and abs(x[i, ch] - med) > n_sigmas * mad:
                out[i, ch] = med
    return out


_hampel_filter_impl = njit(cache=False)(_hampel_filter_py) if njit is not None else _hampel_filter_py


def _hampel_filter(x: np.ndarray, window: int = 250, n_sigmas: float = 3.0) -> np.ndarray:
    return _hampel_filter_impl(np.ascontiguousarray(x, dtype=np.float32), int(window), float(n_sigmas))


def _moving_rms(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    out = np.zeros_like(x, dtype=np.float64)
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    for ch in range(x.shape[1]):
        padded = np.pad(np.square(x[:, ch]), (pad_l, pad_r), mode="edge")
        out[:, ch] = np.sqrt(np.convolve(padded, kernel, mode="valid"))
    return out.astype(np.float32)


def _interp_columns(src_t: np.ndarray, values: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    out = np.zeros((len(dst_t), values.shape[1]), dtype=np.float32)
    for ch in range(values.shape[1]):
        out[:, ch] = np.interp(dst_t, src_t, values[:, ch]).astype(np.float32)
    return out


def preprocess_emg_paper_style(emg_df: pd.DataFrame, channels: List[str]) -> np.ndarray:
    """4th-order Butterworth 20-400 Hz bandpass + Hampel + 250 ms RMS envelope + per-channel max norm."""
    raw = emg_df[channels].to_numpy(dtype=np.float32)
    fs = _estimate_fs(emg_df["Header"].to_numpy(dtype=np.float64))
    centered = raw - np.mean(raw, axis=0, keepdims=True)
    high = min(400.0, fs * 0.45)
    low = min(20.0, high * 0.5)
    if high > low and fs >= 60:
        sos = signal.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
        band = signal.sosfiltfilt(sos, centered, axis=0)
    else:
        band = centered
    rectified = np.abs(band).astype(np.float32)
    win = max(5, int(round(0.25 * fs)))
    env = _moving_rms(_hampel_filter(rectified, window=win, n_sigmas=3.0), window=win)
    ch_max = np.max(env, axis=0, keepdims=True)
    return np.clip(env / (ch_max + 1e-8), 0.0, 1.0).astype(np.float32)


def _find_walk_to_descent_intervals(labels_df: pd.DataFrame, max_gap_s: float = 0.05) -> List[Tuple[float, float, float]]:
    labels = labels_df["Label"].astype(str).to_numpy()
    header = labels_df["Header"].to_numpy(dtype=np.float64)
    runs: List[Tuple[str, float, float]] = []
    start_idx = 0
    for idx in range(1, len(labels)):
        if labels[idx] != labels[start_idx]:
            runs.append((labels[start_idx], float(header[start_idx]), float(header[idx - 1])))
            start_idx = idx
    if len(labels):
        runs.append((labels[start_idx], float(header[start_idx]), float(header[-1])))

    out: List[Tuple[float, float, float]] = []
    for idx in range(len(runs) - 1):
        lbl, st, en = runs[idx]
        nlbl, nst, nen = runs[idx + 1]
        if lbl == "walk-rampdescent" and nlbl == "rampdescent" and (nst - en) <= max_gap_s:
            out.append((st, nst, nen))
    return out


def build_walk_descent_bouts(
    subject_dir: Path,
    *,
    n_channels: int = 11,
    sample_rate: float = 200.0,
    incline: str = "5",
) -> List[Bout]:
    """Extract continuous level-walking -> slope-descent bouts at 200 Hz."""
    bouts: List[Bout] = []
    emg_dir = subject_dir / "ramp" / "emg"
    for emg_path in sorted(emg_dir.glob("*.csv")):
        trial_id = emg_path.stem
        inc, _, _ = _condition_key(trial_id)
        if inc != incline:
            continue
        ik_path = subject_dir / "ramp" / "ik" / f"{trial_id}.csv"
        lbl_path = subject_dir / "ramp" / "conditions" / f"{trial_id}_labels.csv"
        if not ik_path.exists() or not lbl_path.exists():
            continue
        intervals = _find_walk_to_descent_intervals(pd.read_csv(lbl_path))
        if not intervals:
            continue

        emg = pd.read_csv(emg_path)
        ik = pd.read_csv(ik_path)
        channels = [c for c in emg.columns if c != "Header"][:n_channels]
        emg_proc = preprocess_emg_paper_style(emg, channels)
        side = _infer_side(trial_id)
        knee_col = _choose_knee_column(ik, side, "right")
        y_raw = _moving_average_1d(ik[knee_col].to_numpy(dtype=np.float32), window=5)

        eh = emg["Header"].to_numpy(dtype=np.float64)
        ih = ik["Header"].to_numpy(dtype=np.float64)
        for st, sw, en in intervals:
            st = max(st, float(eh[0]), float(ih[0]))
            en = min(en, float(eh[-1]), float(ih[-1]))
            if sw <= st or en <= sw:
                continue
            grid = np.arange(st, en, 1.0 / sample_rate, dtype=np.float64)
            if len(grid) < 30:
                continue
            sw_idx = int(np.searchsorted(grid, sw, side="left"))
            if sw_idx <= 2 or sw_idx >= len(grid) - 2:
                continue
            x = _interp_columns(eh, emg_proc, grid)
            y = _interp_columns(ih, y_raw, grid)
            bouts.append(
                Bout(
                    trial_id=trial_id,
                    side=side,
                    start_time=float(st),
                    switch_time=float(sw),
                    end_time=float(en),
                    x=x,
                    y=y,
                    offsets={"walk_rampdescent": (0, sw_idx), "rampdescent": (sw_idx, len(grid))},
                )
            )
    return sorted(bouts, key=lambda b: (b.trial_id, b.start_time))


def normalize_bouts_from_source(source_bouts: List[Bout], target_bouts: List[Bout]) -> float:
    """Apply min-max target normalization computed strictly on source subjects AB07-AB09."""
    y_src = np.vstack([b.y for b in source_bouts])
    y_min, y_max = float(np.min(y_src)), float(np.max(y_src))
    scale = y_max - y_min + 1e-6
    for bout in source_bouts + target_bouts:
        bout.y = ((bout.y - y_min) / scale).astype(np.float32)
    return y_max - y_min
