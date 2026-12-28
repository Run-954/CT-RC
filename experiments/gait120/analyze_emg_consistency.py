"""Five-scenario 12-channel sEMG consistency analysis on Gait120 (R4 Section 4.2)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import scipy.io

from ctrc.utils import save_json

from .config import SCENES, resolve_gait120_root
from .data import resolve_subject_dir


def _resample_emg(emg: np.ndarray, n_points: int = 100) -> np.ndarray:
    arr = np.asarray(emg, dtype=np.float64)
    if arr.shape[0] == n_points:
        return arr
    src = np.linspace(0.0, 1.0, arr.shape[0])
    dst = np.linspace(0.0, 1.0, n_points)
    out = np.empty((n_points, arr.shape[1]), dtype=np.float64)
    for ch in range(arr.shape[1]):
        out[:, ch] = np.interp(dst, src, arr[:, ch])
    return out


def _pairwise_corr(values: np.ndarray) -> float:
    valid = values[np.std(values, axis=1) > 1e-10]
    if valid.shape[0] < 2:
        return float("nan")
    corr = np.corrcoef(valid)
    vals = corr[np.triu_indices(valid.shape[0], 1)]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else float("nan")


def analyze_emg_consistency(
    data_root: Path,
    output_dir: Path,
    *,
    subjects: Sequence[int] = tuple(range(1, 21)),
    n_points: int = 100,
) -> Dict:
    rows: List[Dict] = []
    for scene in SCENES:
        cycles: List[np.ndarray] = []
        for sid in subjects:
            mat_path = resolve_subject_dir(data_root, sid) / "EMG" / "ProcessedData_converted.mat"
            if not mat_path.exists():
                continue
            task_struct = scipy.io.loadmat(mat_path)[scene][0, 0]
            for trial_key in sorted(k for k in (task_struct.dtype.names or []) if k.startswith("Trial")):
                trial_struct = task_struct[trial_key][0, 0]
                for step_key in sorted(k for k in (trial_struct.dtype.names or []) if k.startswith("Step")):
                    raw_emg = np.asarray(trial_struct[step_key][0, 0]["EMGs_norm"], dtype=np.float64)
                    if raw_emg.shape[0] >= 2:
                        cycles.append(_resample_emg(raw_emg, n_points))

        arr = np.asarray(cycles, dtype=np.float64)
        ch_corrs = [_pairwise_corr(arr[:, :, ch]) for ch in range(arr.shape[2])]
        rows.append(
            {
                "scene": scene,
                "n_cycles": int(arr.shape[0]),
                "avg_pairwise_r_flattened": _pairwise_corr(arr.reshape(arr.shape[0], -1)),
                "avg_pairwise_r_channel_mean": float(np.nanmean(ch_corrs)),
                "phase_channel_sd_mean": float(np.mean(np.std(arr, axis=0))),
            }
        )

    out = {"subjects": list(subjects), "n_points": n_points, "rows": rows}
    save_json(output_dir / "emg_scene_consistency_summary.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 12-channel sEMG consistency across five Gait120 scenes.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_emg_consistency"))
    args = parser.parse_args()

    res = analyze_emg_consistency(resolve_gait120_root(args.data_root), args.output_dir)
    for row in res["rows"]:
        print(
            f"{row['scene']:14s} (n={row['n_cycles']:4d}): "
            f"flat_r={row['avg_pairwise_r_flattened']:.2f}, channel_r={row['avg_pairwise_r_channel_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
