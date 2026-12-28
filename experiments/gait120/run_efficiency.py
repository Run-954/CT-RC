"""CPU computational complexity and latency benchmark on Gait120 (Table 2 & Fig. 4)."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Dict

import numpy as np

from ctrc import CTRCModel, LSTMRegressor, TCNLSTMRegressor, benchmark_latency_ms, set_global_seed
from ctrc.utils import save_json

from .config import Gait120Config, TERRAIN_MODES, resolve_gait120_root
from .data import load_gait120_protocol


def run_efficiency_benchmark(data_root: Path, output_dir: Path) -> Dict:
    cfg = Gait120Config()
    set_global_seed(cfg.random_seed)
    mode_data = load_gait120_protocol(data_root, cfg)

    x_by_mode = {TERRAIN_MODES[m]: mode_data[m].x_train for m in sorted(TERRAIN_MODES)}
    y_by_mode = {TERRAIN_MODES[m]: mode_data[m].y_train for m in sorted(TERRAIN_MODES)}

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
    # Warm up Numba JIT before timing
    _ = ctrc.reservoir.transform_trial(mode_data[1].x_train[0])
    ctrc.fit_multi_mode(x_by_mode, y_by_mode)

    ft_times, infer_ms = [], []
    for mode_id, scene in TERRAIN_MODES.items():
        for sid in cfg.test_subjects:
            split = mode_data[mode_id].test[sid]
            t0 = perf_counter()
            ctrc.adapt_mode(split["x_ft"], split["y_ft"], scene)
            ft_times.append(perf_counter() - t0)
            sample = split["x_test"][0]
            infer_ms.append(benchmark_latency_ms(lambda: ctrc.predict_mode(sample, scene)))

    lstm = LSTMRegressor(cfg.lstm_params, device="cpu")
    tcn_lstm = TCNLSTMRegressor(cfg.tcn_lstm_params, device="cpu")
    sample_list = [mode_data[1].test[cfg.test_subjects[0]]["x_test"][0]]
    lstm_infer = benchmark_latency_ms(lambda: lstm.predict(sample_list))
    tcn_infer = benchmark_latency_ms(lambda: tcn_lstm.predict(sample_list))

    summary = {
        "CT-RC": {
            "trainable_params": ctrc.num_trainable_parameters,
            "train_time_sec": round(ctrc.train_time, 3),
            "finetune_time_mean_sec": round(float(np.mean(ft_times)), 4),
            "infer_time_mean_ms": round(float(np.mean(infer_ms)), 3),
        },
        "LSTM-FT": {
            "trainable_params": lstm.num_parameters(),
            "infer_time_mean_ms": round(lstm_infer, 3),
        },
        "TCN-LSTM-FT": {
            "trainable_params": tcn_lstm.num_parameters(),
            "infer_time_mean_ms": round(tcn_infer, 3),
        },
    }
    save_json(output_dir / "efficiency_benchmark.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU fine-tuning and inference latency.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_efficiency"))
    args = parser.parse_args()

    res = run_efficiency_benchmark(resolve_gait120_root(args.data_root), args.output_dir)
    for name, stats in res.items():
        print(f"{name:12s}: {stats}")


if __name__ == "__main__":
    main()
