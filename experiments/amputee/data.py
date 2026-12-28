"""Leakage-free cycle loader for the clinical amputee dataset (Fudan Ethics FE23262I).

Raw clinical data are not redistributed in this repository; researchers may request
access from the corresponding author as described in the Data Availability statement.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
from scipy import signal
from scipy.io import loadmat

SOURCE_SUBJECTS = tuple(f"HS{i}" for i in range(1, 7))
AMPUTEE_SUBJECTS = ("AS1", "AS2", "AS3")
SCENE_ORDER = ("S4x0", "ascent", "descent", "u4", "d4")
SCENE_LABELS = {
    "S4x0": "Level walking",
    "ascent": "Slope ascent",
    "descent": "Slope descent",
    "u4": "Stair ascent",
    "d4": "Stair descent",
}

_TRIALS = dict(
    zip(
        SOURCE_SUBJECTS + AMPUTEE_SUBJECTS,
        ("Lv", "Zhou", "Song", "Trial_8", "Trial_9", "Trial_11", "Jiang_2024", "Xu", "Wang"),
        strict=True,
    )
)
_TERRAIN = {"S4x0": "treadmill", "ascent": "slope", "descent": "slope", "u4": "stairs", "d4": "stairs"}
_MUSCLES = ("GLUT_MAX", "VLO", "RECTUS_FEM", "BICEPS_FEM")
CYCLE_SAMPLES = 200
RATIO = 20
EMG_POINTS = CYCLE_SAMPLES * RATIO
EPS = 1e-6


def resolve_amputee_root(cli_path: str | Path | None = None) -> Path:
    raw = str(cli_path) if cli_path is not None else os.environ.get("AMPUTEE_DATA_ROOT", "")
    if not raw:
        raise ValueError(
            "Clinical amputee dataset root not specified. Pass --data-root or set AMPUTEE_DATA_ROOT. "
            "Note: raw clinical data (Ethics FE23262I) are available upon request from the corresponding author."
        )
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Clinical amputee dataset directory does not exist: {path}")
    return path


@dataclass(frozen=True)
class Cycles:
    """Chronological gait cycles: x [n, 200, 4], y_deg [n, 200]."""

    x: np.ndarray
    y_deg: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    n_cal: int

    @property
    def shared_endpoint(self) -> bool:
        return bool(self.n_cal and self.ends[self.n_cal - 1] == self.starts[self.n_cal])


@dataclass(frozen=True)
class AngleScale:
    """Target knee-angle bounds computed strictly on healthy source subjects HS1-HS6."""

    y_min: float
    y_max: float

    def normalize(self, degrees: np.ndarray) -> np.ndarray:
        return (degrees - self.y_min) / (self.y_max - self.y_min + EPS)

    def degrees(self, normalized: np.ndarray) -> np.ndarray:
        return normalized.astype(np.float64) * (self.y_max - self.y_min + EPS) + self.y_min


def _grf_indices(group: h5py.Group, knee_rad: np.ndarray, side: str) -> Tuple[np.ndarray, np.ndarray]:
    original = group["Kinematics"]["Knee" + side][:]
    rows = {row.tobytes(): i for i, row in enumerate(original)}
    ids = [rows[row.tobytes()] for row in knee_rad]
    starts, ends = (group["GRF"][k][:].ravel()[ids].astype(int) for k in ("start", "end"))
    return starts, ends


def _calibration_envelope(
    raw: h5py.Group,
    keys: list[str],
    starts: np.ndarray,
    ends: np.ndarray,
    omit_last: bool,
) -> np.ndarray:
    """Filter calibration bouts strictly inside their own boundaries (zero test leakage)."""
    band = signal.butter(4, (20, 500), btype="bandpass", fs=2000, output="sos")
    low = signal.butter(2, 5, fs=2000, output="sos")
    x = np.empty((len(starts), EMG_POINTS, len(keys)))
    for ids in np.split(np.arange(len(starts)), np.flatnonzero(starts[1:] != ends[:-1]) + 1):
        first, last = starts[ids[0]], ends[ids[-1]]
        stop = last + 1 - int(omit_last and ids[-1] == len(starts) - 1)
        samples = np.column_stack([raw[k][0, first:stop] for k in keys])
        centered = samples - samples.mean(axis=0)
        filtered = signal.sosfiltfilt(band, centered, axis=0, padtype="odd", padlen=24)
        env = signal.sosfiltfilt(low, np.abs(filtered), axis=0, padtype="odd", padlen=6)
        for i in ids:
            phase = np.linspace(starts[i], ends[i], EMG_POINTS)
            for ch in range(len(keys)):
                x[i, :, ch] = np.interp(phase, np.arange(first, stop), env[:, ch])
    return x


def load_amputee_cycles(data_dir: Path) -> Tuple[Dict[Tuple[str, str], Cycles], AngleScale]:
    """Load all 9 subjects (HS1-HS6, AS1-AS3) across 5 scenarios with leakage-free calibration."""
    folder = data_dir.parent / "Matlab_Code" / "Emg_Preprocessed"
    paths = {
        "cycles": data_dir / "data_EMG2motion.mat",
        "grf": data_dir / "DataNormalized.mat",
        "envelope": folder / "EmgPreProcessed_NonNormalized.mat",
        "raw": folder / "EmgRaw.mat",
    }
    d = loadmat(paths["cycles"], simplify_cells=True)["data_EMG2motion"]
    records: Dict[Tuple[str, str], Cycles] = {}
    peaks = []

    with h5py.File(paths["grf"]) as g, h5py.File(paths["envelope"]) as e, h5py.File(paths["raw"]) as r:
        for subj in _TRIALS:
            is_target = subj in AMPUTEE_SUBJECTS
            side = "L" if subj == "AS1" else "R"
            keys = [f"{m}_{side}" for m in _MUSCLES]
            for mode in SCENE_ORDER:
                node = d[subj][mode]
                group = f"{_TRIALS[subj]}/{side}/{_TERRAIN[mode]}"
                knee = node["Kinematics"]["KneeP" if is_target else "Knee"].T
                emg = node["EMG"]["EMG_normalized"][:4]
                n = len(knee)
                n_cal = max(1, int(round(n * 0.3))) if is_target else 0

                x = emg[:, : n * EMG_POINTS].T.reshape(n, EMG_POINTS, 4).copy()
                starts, ends = _grf_indices(g["DataNormalized"][group][mode], knee, side)
                shared = bool(n_cal and ends[n_cal - 1] == starts[n_cal])
                shift = 1026960 if (subj, mode) == ("HS4", "S4x0") else 0
                left, right = starts * RATIO - 1 + shift, ends * RATIO - 1 + shift

                anchors = np.column_stack([e["EmgPreProcessed_NonNormalized"][group][k][0, left] for k in keys])
                gain = anchors[0] / x[0, 0]
                x *= gain
                if is_target:
                    x[:n_cal] = _calibration_envelope(r["EmgRaw"][group], keys, left[:n_cal], right[:n_cal], shared)
                reduced = signal.resample_poly(x, 1, RATIO, axis=1, window=("kaiser", 5.0), padtype="line")
                records[(subj, mode)] = Cycles(reduced, np.rad2deg(knee), starts, ends, n_cal)
                if subj in SOURCE_SUBJECTS:
                    peaks.append(x.max(axis=1))

    ref = np.sort(np.vstack(peaks), axis=0)[-10:].mean(axis=0)
    for c in records.values():
        c.x[:] /= ref
    hs_angles = np.vstack([records[(s, m)].y_deg for s in SOURCE_SUBJECTS for m in SCENE_ORDER])
    return records, AngleScale(float(hs_angles.min()), float(hs_angles.max()))
