"""Train and evaluate deep learning baselines (LSTM, LSTM-FT, TCN-LSTM, TCN-LSTM-FT) on Gait120."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, List

import numpy as np

from ctrc import LSTMRegressor, TCNLSTMRegressor, compute_metrics, set_global_seed
from ctrc.utils import save_json

from .config import Gait120Config, SCENES, TERRAIN_MODES, resolve_gait120_root
from .data import load_gait120_protocol, window_cycle_lists


def run_deep_baselines(
    data_root: Path,
    output_dir: Path,
    *,
    device: str | None = None,
    models: List[str] | None = None,
) -> Dict:
    cfg = Gait120Config()
    models = models or ["LSTM", "TCN-LSTM"]
    mode_data = load_gait120_protocol(data_root, cfg)

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arch in models:
        summary[arch] = {}
        summary[f"{arch}-FT"] = {}
        for mode_id in sorted(TERRAIN_MODES):
            scene = TERRAIN_MODES[mode_id]
            md = mode_data[mode_id]
            set_global_seed(cfg.random_seed)

            if arch == "LSTM":
                x_tr, y_tr = window_cycle_lists(md.x_train, md.y_train, window_size=50, stride=20)
                x_va, y_va = window_cycle_lists(md.x_val, md.y_val, window_size=50, stride=20)
                base = LSTMRegressor(cfg.lstm_params, device=device)
            else:
                x_tr, y_tr = md.x_train, md.y_train
                x_va, y_va = md.x_val, md.y_val
                base = TCNLSTMRegressor(cfg.tcn_lstm_params, device=device)

            base.fit(x_tr, y_tr, x_va, y_va)
            zs_rmses, zs_r2s, ft_rmses, ft_r2s = [], [], [], []

            for sid in cfg.test_subjects:
                split = md.test[sid]
                y_true_deg = md.y_norm.denormalize(np.concatenate(split["y_test"], axis=0))

                # Zero-shot evaluation
                y_zs_deg = md.y_norm.denormalize(base.predict(split["x_test"]))
                m_zs = compute_metrics(y_true_deg, y_zs_deg, skip_initial=cfg.skip_initial)
                zs_rmses.append(m_zs["RMSE"])
                zs_r2s.append(m_zs["R2"])

                # Fine-tuned evaluation on 30% calibration cycles (CPU for fair deployment timing)
                ft_model = copy.deepcopy(base)
                if arch == "LSTM":
                    x_ft, y_ft = window_cycle_lists(split["x_ft"], split["y_ft"], window_size=50, stride=20)
                else:
                    x_ft, y_ft = split["x_ft"], split["y_ft"]
                ft_model.params["learning_rate"] = float(ft_model.params["learning_rate"]) * 0.5
                ft_model.fit(x_ft, y_ft)
                y_ft_deg = md.y_norm.denormalize(ft_model.predict(split["x_test"]))
                m_ft = compute_metrics(y_true_deg, y_ft_deg, skip_initial=cfg.skip_initial)
                ft_rmses.append(m_ft["RMSE"])
                ft_r2s.append(m_ft["R2"])

            summary[arch][scene] = {
                "RMSE_mean": float(np.mean(zs_rmses)),
                "RMSE_std": float(np.std(zs_rmses)),
                "R2_mean": float(np.mean(zs_r2s)),
            }
            summary[f"{arch}-FT"][scene] = {
                "RMSE_mean": float(np.mean(ft_rmses)),
                "RMSE_std": float(np.std(ft_rmses)),
                "R2_mean": float(np.mean(ft_r2s)),
            }

    save_json(output_dir / "deep_baselines_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate LSTM and TCN-LSTM baselines on Gait120.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_baselines"))
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto)")
    args = parser.parse_args()

    res = run_deep_baselines(resolve_gait120_root(args.data_root), args.output_dir, device=args.device)
    for model_name, scene_dict in res.items():
        macro = float(np.mean([scene_dict[s]["RMSE_mean"] for s in SCENES]))
        print(f"{model_name:14s}: Macro RMSE = {macro:.2f} deg")


if __name__ == "__main__":
    main()
