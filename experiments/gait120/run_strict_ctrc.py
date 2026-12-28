"""Run strict three-way CT-RC & TDR evaluation on Gait120 (R4 Section 3.2).

Reproduces:
  - CT-RC five-scenario macro RMSE = 7.82 deg (R^2 = 0.839)
  - LevelWalking: 5.82 +/- 0.90 deg, SlopeAscent: 6.93 +/- 1.51 deg,
    SlopeDescent: 8.87 +/- 2.13 deg, StairAscent: 7.15 +/- 0.86 deg,
    StairDescent: 10.31 +/- 2.92 deg.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from ctrc import CTRCModel, TDRRegressor, compute_metrics, set_global_seed
from ctrc.utils import save_json

from .config import Gait120Config, SCENES, TERRAIN_MODES, resolve_gait120_root
from .data import load_gait120_protocol


def run_strict_ctrc(data_root: Path, output_dir: Path, cfg: Gait120Config | None = None) -> Dict:
    cfg = cfg or Gait120Config()
    set_global_seed(cfg.random_seed)
    mode_data = load_gait120_protocol(data_root, cfg)

    x_by_mode = {TERRAIN_MODES[m]: mode_data[m].x_train for m in sorted(TERRAIN_MODES)}
    y_by_mode = {TERRAIN_MODES[m]: mode_data[m].y_train for m in sorted(TERRAIN_MODES)}

    # CT-RC (single reservoir + 5 mode Conceptors + shared source readout)
    set_global_seed(cfg.random_seed)
    ctrc = CTRCModel(
        n_channels=int(cfg.rc_params["n_channels"]),
        n_nodes_per_channel=int(cfg.rc_params["n_nodes_per_channel"]),
        eta=float(cfg.rc_params["eta"]),
        gamma=float(cfg.rc_params["gamma"]),
        alpha=float(cfg.rc_params["alpha"]),
        theta=float(cfg.rc_params["theta"]),
        aperture=cfg.conceptor_aperture,
        mu=cfg.transfer_mu,
        lambda_src=float(cfg.rc_params["lambda_src"]),
        use_global_rng=True,
    )
    ctrc.fit_multi_mode(x_by_mode, y_by_mode)

    per_scene_rmse: Dict[str, List[float]] = {s: [] for s in SCENES}
    per_scene_r2: Dict[str, List[float]] = {s: [] for s in SCENES}
    tdr_scene_rmse: Dict[str, List[float]] = {s: [] for s in SCENES}
    tdr_scene_r2: Dict[str, List[float]] = {s: [] for s in SCENES}
    predictions: List[Dict] = []

    for mode_id in sorted(TERRAIN_MODES):
        scene = TERRAIN_MODES[mode_id]
        md = mode_data[mode_id]

        # Zero-shot TDR baseline for this mode
        set_global_seed(cfg.random_seed)
        tdr = TDRRegressor(
            n_channels=int(cfg.rc_params["n_channels"]),
            n_nodes_per_channel=int(cfg.rc_params["n_nodes_per_channel"]),
            eta=float(cfg.rc_params["eta"]),
            gamma=float(cfg.rc_params["gamma"]),
            alpha=float(cfg.rc_params["alpha"]),
            theta=float(cfg.rc_params["theta"]),
            lambda_reg=float(cfg.rc_params["lambda_reg"]),
            use_global_rng=True,
        )
        tdr.fit(md.x_train, md.y_train)

        for sid in cfg.test_subjects:
            split = md.test[sid]
            y_true_deg = md.y_norm.denormalize(np.concatenate(split["y_test"], axis=0))

            # Adapted CT-RC
            ctrc.adapt_mode(split["x_ft"], split["y_ft"], scene)
            y_pred_ctrc_deg = md.y_norm.denormalize(ctrc.predict_mode(split["x_test"], scene, use_adapted=True))
            m_ctrc = compute_metrics(y_true_deg, y_pred_ctrc_deg, skip_initial=cfg.skip_initial)
            per_scene_rmse[scene].append(m_ctrc["RMSE"])
            per_scene_r2[scene].append(m_ctrc["R2"])

            predictions.append(
                {
                    "scene": scene,
                    "subject": f"S{sid:03d}",
                    "model": "CT-RC",
                    "RMSE": m_ctrc["RMSE"],
                    "R2": m_ctrc["R2"],
                    "y_true": y_true_deg.ravel().tolist(),
                    "y_pred": y_pred_ctrc_deg.ravel().tolist(),
                }
            )

            # Zero-shot TDR
            y_pred_tdr_deg = md.y_norm.denormalize(tdr.predict(split["x_test"], adapted=False))
            m_tdr = compute_metrics(y_true_deg, y_pred_tdr_deg, skip_initial=cfg.skip_initial)
            tdr_scene_rmse[scene].append(m_tdr["RMSE"])
            tdr_scene_r2[scene].append(m_tdr["R2"])

    summary = {
        "protocol": {
            "train_subjects": cfg.train_subjects,
            "val_subjects": cfg.val_subjects,
            "test_subjects": cfg.test_subjects,
            "aperture": cfg.conceptor_aperture,
            "mu": cfg.transfer_mu,
            "n_nodes_per_channel": int(cfg.rc_params["n_nodes_per_channel"]),
            "trainable_params": ctrc.num_trainable_parameters,
        },
        "rmse": {
            "CT-RC": {s: float(np.mean(per_scene_rmse[s])) for s in SCENES},
            "TDR": {s: float(np.mean(tdr_scene_rmse[s])) for s in SCENES},
        },
        "rmse_std": {
            "CT-RC": {s: float(np.std(per_scene_rmse[s])) for s in SCENES},
            "TDR": {s: float(np.std(tdr_scene_rmse[s])) for s in SCENES},
        },
        "r2": {
            "CT-RC": {s: float(np.mean(per_scene_r2[s])) for s in SCENES},
            "TDR": {s: float(np.mean(tdr_scene_r2[s])) for s in SCENES},
        },
        "macro": {
            "CT-RC_RMSE": float(np.mean([np.mean(per_scene_rmse[s]) for s in SCENES])),
            "CT-RC_R2": float(np.mean([np.mean(per_scene_r2[s]) for s in SCENES])),
            "TDR_RMSE": float(np.mean([np.mean(tdr_scene_rmse[s]) for s in SCENES])),
            "TDR_R2": float(np.mean([np.mean(tdr_scene_r2[s]) for s in SCENES])),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "strict_ctrc_summary.json", summary)
    save_json(output_dir / "strict_ctrc_predictions.json", {"predictions": predictions})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gait120 strict 3-way CT-RC & TDR benchmark.")
    parser.add_argument("--data-root", type=Path, default=None, help="Path to local Gait120 dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_strict_ctrc"))
    args = parser.parse_args()

    data_root = resolve_gait120_root(args.data_root)
    summary = run_strict_ctrc(data_root, args.output_dir)
    print(f"CT-RC Macro RMSE = {summary['macro']['CT-RC_RMSE']:.2f} deg, R^2 = {summary['macro']['CT-RC_R2']:.3f}")
    print(f"TDR   Macro RMSE = {summary['macro']['TDR_RMSE']:.2f} deg, R^2 = {summary['macro']['TDR_R2']:.3f}")
    for s in SCENES:
        print(
            f"  {s:14s}: CT-RC = {summary['rmse']['CT-RC'][s]:.2f} +/- {summary['rmse_std']['CT-RC'][s]:.2f} deg "
            f"(R^2={summary['r2']['CT-RC'][s]:.3f})"
        )


if __name__ == "__main__":
    main()
