"""Gait120 dataset loader and leakage-free three-way split protocol (Section 2.1)."""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io

from .config import Gait120Config, TERRAIN_MODES


@dataclass(frozen=True)
class NormStats:
    """Source-domain knee-angle min-max bounds computed strictly on S001-S013."""

    y_min: float
    y_max: float

    @property
    def span(self) -> float:
        return self.y_max - self.y_min + 1e-6

    def normalize(self, arr: np.ndarray) -> np.ndarray:
        return (np.asarray(arr, dtype=np.float32) - self.y_min) / self.span

    def denormalize(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32) * self.span + self.y_min


@dataclass
class ModeData:
    y_norm: NormStats
    x_train: List[np.ndarray]
    y_train: List[np.ndarray]
    x_val: List[np.ndarray]
    y_val: List[np.ndarray]
    val_by_subject: Dict[int, Dict[str, List[np.ndarray]]]
    test: Dict[int, Dict[str, List[np.ndarray]]]


def _read_opensim_mot(file_path: Path) -> pd.DataFrame | None:
    try:
        header_lines = 0
        with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                header_lines += 1
                if line.strip() == "endheader":
                    break
        return pd.read_csv(file_path, sep="\t", skiprows=header_lines)
    except Exception:
        return None


def resolve_subject_dir(root: Path, subject_idx: int) -> Path:
    group_start = ((subject_idx - 1) // 10) * 10 + 1
    group_end = group_start + 9
    direct = root / f"Gait120_{group_start:03d}_to_{group_end:03d}" / f"S{subject_idx:03d}"
    if direct.exists():
        return direct
    matches = glob.glob(str(root / "**" / f"S{subject_idx:03d}"), recursive=True)
    if matches:
        return Path(matches[0])
    raise FileNotFoundError(f"Subject folder S{subject_idx:03d} not found under {root}")


def load_subject_mode(
    data_root: Path,
    subject_idx: int,
    mode_idx: int,
    *,
    joint_col: str = "knee_angle_r",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load 100 Hz aligned 12-channel MVC-normalized sEMG and right knee angle cycles."""
    task_name = TERRAIN_MODES[mode_idx]
    subject_dir = resolve_subject_dir(data_root, subject_idx)
    emg_path = subject_dir / "EMG" / "ProcessedData_converted.mat"
    if not emg_path.exists():
        raise FileNotFoundError(f"Missing Gait120 EMG file: {emg_path}")

    mat_data = scipy.io.loadmat(emg_path)
    task_struct = mat_data[task_name][0, 0]
    trial_keys = sorted(k for k in (task_struct.dtype.names or []) if k.startswith("Trial"))

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for trial_key in trial_keys:
        trial_struct = task_struct[trial_key][0, 0]
        step_keys = sorted(k for k in (trial_struct.dtype.names or []) if k.startswith("Step"))
        for step_key in step_keys:
            step_data = trial_struct[step_key][0, 0]
            raw_emg = np.asarray(step_data["EMGs_norm"], dtype=np.float32)
            mot_path = subject_dir / "JointAngle" / task_name / trial_key / f"{step_key}.mot"
            mot_df = _read_opensim_mot(mot_path)
            if mot_df is None or joint_col not in mot_df.columns:
                continue

            raw_angle = np.asarray(mot_df[joint_col].values, dtype=np.float32)
            emg_100hz = raw_emg[::20, :]
            min_len = min(emg_100hz.shape[0], raw_angle.shape[0])
            if min_len == 0:
                continue
            x_list.append(emg_100hz[:min_len, :])
            y_list.append(raw_angle[:min_len].reshape(-1, 1))
    return x_list, y_list


def load_batch_mode(
    data_root: Path,
    subjects: Sequence[int],
    mode_idx: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    x_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    for sid in subjects:
        xs, ys = load_subject_mode(data_root, sid, mode_idx)
        x_all.extend(xs)
        y_all.extend(ys)
    return x_all, y_all


def split_chronological(
    x_list: List[np.ndarray],
    y_list: List[np.ndarray],
    ratio: float,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Chronologically split gait cycles into calibration (first ratio) and test."""
    if not x_list:
        return [], [], [], []
    n = len(x_list)
    n_cal = max(1, min(n - 1, int(round(n * ratio))))
    return x_list[:n_cal], y_list[:n_cal], x_list[n_cal:], y_list[n_cal:]


def window_cycle_lists(
    x_list: List[np.ndarray],
    y_list: List[np.ndarray],
    *,
    window_size: int = 50,
    stride: int = 20,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    x_wins: List[np.ndarray] = []
    y_wins: List[np.ndarray] = []
    for x_step, y_step in zip(x_list, y_list):
        if x_step.shape[0] < window_size:
            continue
        for start in range(0, x_step.shape[0] - window_size + 1, stride):
            end = start + window_size
            x_wins.append(np.asarray(x_step[start:end], dtype=np.float32))
            y_wins.append(np.asarray(y_step[start:end], dtype=np.float32).reshape(-1, 1))
    return x_wins, y_wins


def compute_source_y_norm(data_root: Path, cfg: Gait120Config) -> NormStats:
    """Compute knee-angle min-max exclusively on source training subjects S001-S013."""
    y_all: List[np.ndarray] = []
    for mode_id in TERRAIN_MODES:
        _, ys = load_batch_mode(data_root, cfg.train_subjects, mode_id)
        y_all.extend(ys)
    if not y_all:
        raise RuntimeError(f"No Gait120 training trials loaded from {data_root}")
    stacked = np.concatenate(y_all, axis=0)
    return NormStats(y_min=float(np.min(stacked)), y_max=float(np.max(stacked)))


def load_gait120_protocol(data_root: Path, cfg: Gait120Config) -> Dict[int, ModeData]:
    """Load all five gait scenarios under the R4 strict subject-level three-way split."""
    y_norm = compute_source_y_norm(data_root, cfg)
    out: Dict[int, ModeData] = {}

    for mode_id in TERRAIN_MODES:
        x_train, y_train = load_batch_mode(data_root, cfg.train_subjects, mode_id)
        x_val, y_val = load_batch_mode(data_root, cfg.val_subjects, mode_id)
        y_train_n = [y_norm.normalize(y) for y in y_train]
        y_val_n = [y_norm.normalize(y) for y in y_val]

        val_per_subj: Dict[int, Dict[str, List[np.ndarray]]] = {}
        for sid in cfg.val_subjects:
            xs, ys = load_subject_mode(data_root, sid, mode_id)
            if not xs:
                continue
            ys_n = [y_norm.normalize(y) for y in ys]
            x_ft, y_ft, x_te, y_te = split_chronological(xs, ys_n, cfg.ft_ratio)
            val_per_subj[sid] = {"x_ft": x_ft, "y_ft": y_ft, "x_test": x_te, "y_test": y_te}

        test_per_subj: Dict[int, Dict[str, List[np.ndarray]]] = {}
        for sid in cfg.test_subjects:
            xs, ys = load_subject_mode(data_root, sid, mode_id)
            if not xs:
                continue
            ys_n = [y_norm.normalize(y) for y in ys]
            x_ft, y_ft, x_te, y_te = split_chronological(xs, ys_n, cfg.ft_ratio)
            test_per_subj[sid] = {
                "x_full": xs,
                "y_full": ys_n,
                "x_ft": x_ft,
                "y_ft": y_ft,
                "x_test": x_te,
                "y_test": y_te,
            }

        out[mode_id] = ModeData(
            y_norm=y_norm,
            x_train=x_train,
            y_train=y_train_n,
            x_val=x_val,
            y_val=y_val_n,
            val_by_subject=val_per_subj,
            test=test_per_subj,
        )
    return out
