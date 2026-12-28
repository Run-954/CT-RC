"""Quantitative Conceptor spectral & readout-transfer analysis (R4 Section 4.2).

Reproduces:
  - Per-mode effective dimensionality tr(C_s): 37.6-45.7 (mean 42.5 +/- 3.5, 3.9% of 1,080)
  - Pooled 5-mode Conceptor tr(C_pool): 46.3 vs non-overlapping sum 212.5 (ratio 0.218)
  - Pairwise Frobenius cosine similarity: 0.961 +/- 0.012 (min 0.951, max 0.991)
  - Readout transfer shift across 20 unseen adaptations: 0.98% +/- 0.39% L2 shift,
    cosine > 0.9999, reducing macro RMSE by 40.1% (13.05 deg -> 7.82 deg).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np

from ctrc import (
    CTRCModel,
    compute_metrics,
    conceptor_spectral_stats,
    frobenius_cosine,
    set_global_seed,
)
from ctrc.conceptor import pooled_conceptor
from ctrc.utils import save_json

from .config import Gait120Config, SCENES, TERRAIN_MODES, resolve_gait120_root
from .data import load_gait120_protocol


def _vec_cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_conceptor_analysis(data_root: Path, output_dir: Path) -> Dict:
    cfg = Gait120Config()
    set_global_seed(cfg.random_seed)
    mode_data = load_gait120_protocol(data_root, cfg)

    x_by_mode = {TERRAIN_MODES[m]: mode_data[m].x_train for m in sorted(TERRAIN_MODES)}
    y_by_mode = {TERRAIN_MODES[m]: mode_data[m].y_train for m in sorted(TERRAIN_MODES)}

    set_global_seed(cfg.random_seed)
    model = CTRCModel(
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
    model.fit_multi_mode(x_by_mode, y_by_mode)

    mode_stats = {s: conceptor_spectral_stats(model.conceptors[s]) for s in SCENES}
    raw_states = [model.reservoir.transform_batch(x_by_mode[s]) for s in SCENES]
    c_pooled = pooled_conceptor(raw_states, cfg.conceptor_aperture)
    pooled_stats = conceptor_spectral_stats(c_pooled)

    sum_deff = sum(mode_stats[s]["d_eff_trace"] for s in SCENES)
    deff_vals = [mode_stats[s]["d_eff_trace"] for s in SCENES]

    pair_cos = {}
    for i, si in enumerate(SCENES):
        for j in range(i + 1, len(SCENES)):
            sj = SCENES[j]
            pair_cos[f"{si}_vs_{sj}"] = frobenius_cosine(model.conceptors[si], model.conceptors[sj])
    cos_vals = list(pair_cos.values())

    # Readout transfer shift across all 20 unseen subject-mode adaptations
    w_src = np.asarray(model.ridge.coef_, dtype=np.float64).ravel()
    w_src_norm = float(np.linalg.norm(w_src))
    rel_l2_list, cos_w_list = [], []
    src_rmses, adp_rmses = [], []
    for mode_id, scene in TERRAIN_MODES.items():
        md = mode_data[mode_id]
        for sid in cfg.test_subjects:
            split = md.test[sid]
            y_true = md.y_norm.denormalize(np.concatenate(split["y_test"], axis=0))

            p_src = md.y_norm.denormalize(model.predict_mode(split["x_test"], scene, use_adapted=False))
            src_rmses.append(compute_metrics(y_true, p_src, skip_initial=cfg.skip_initial)["RMSE"])

            model.adapt_mode(split["x_ft"], split["y_ft"], scene)
            w_tgt = np.asarray(model.adapted_coef_, dtype=np.float64).ravel()
            rel_l2_list.append(100.0 * float(np.linalg.norm(w_tgt - w_src)) / w_src_norm)
            cos_w_list.append(_vec_cos(w_src, w_tgt))

            p_adp = md.y_norm.denormalize(model.predict_mode(split["x_test"], scene, use_adapted=True))
            adp_rmses.append(compute_metrics(y_true, p_adp, skip_initial=cfg.skip_initial)["RMSE"])

    src_macro = float(np.mean(src_rmses))
    adp_macro = float(np.mean(adp_rmses))

    stats = {
        "ambient_dim": model.reservoir.state_dim,
        "per_mode_conceptor": mode_stats,
        "conceptor_summary": {
            "d_eff_mean": float(np.mean(deff_vals)),
            "d_eff_std": float(np.std(deff_vals)),
            "d_eff_min": float(np.min(deff_vals)),
            "d_eff_max": float(np.max(deff_vals)),
            "d_eff_sum": float(sum_deff),
            "d_eff_pooled": float(pooled_stats["d_eff_trace"]),
            "subspace_compression_ratio": float(pooled_stats["d_eff_trace"] / sum_deff),
            "pairwise_frob_cos_mean": float(np.mean(cos_vals)),
            "pairwise_frob_cos_std": float(np.std(cos_vals)),
            "pairwise_frob_cos_min": float(np.min(cos_vals)),
            "pairwise_frob_cos_max": float(np.max(cos_vals)),
        },
        "pairwise_frob_cosine": pair_cos,
        "readout_transfer_summary": {
            "n_adaptations": len(rel_l2_list),
            "rel_l2_shift_pct_mean": float(np.mean(rel_l2_list)),
            "rel_l2_shift_pct_std": float(np.std(rel_l2_list)),
            "weight_cos_min": float(np.min(cos_w_list)),
            "source_only_macro_rmse_deg": src_macro,
            "adapted_macro_rmse_deg": adp_macro,
            "macro_rmse_reduction_pct": 100.0 * (1.0 - adp_macro / src_macro),
        },
    }
    save_json(output_dir / "conceptor_readout_stats.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 4.2 Conceptor spectral & readout transfer analysis.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_conceptor_analysis"))
    args = parser.parse_args()

    res = run_conceptor_analysis(resolve_gait120_root(args.data_root), args.output_dir)
    cs = res["conceptor_summary"]
    rt = res["readout_transfer_summary"]
    print(
        f"Conceptor d_eff = {cs['d_eff_mean']:.1f} +/- {cs['d_eff_std']:.1f} "
        f"(pooled={cs['d_eff_pooled']:.1f}, ratio={cs['subspace_compression_ratio']:.3f})"
    )
    print(
        f"Pairwise cosine = {cs['pairwise_frob_cos_mean']:.3f} +/- {cs['pairwise_frob_cos_std']:.3f} "
        f"[{cs['pairwise_frob_cos_min']:.3f}, {cs['pairwise_frob_cos_max']:.3f}]"
    )
    print(
        f"Readout L2 shift = {rt['rel_l2_shift_pct_mean']:.2f}% +/- {rt['rel_l2_shift_pct_std']:.2f}%, "
        f"RMSE: {rt['source_only_macro_rmse_deg']:.2f} -> {rt['adapted_macro_rmse_deg']:.2f} deg "
        f"(-{rt['macro_rmse_reduction_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
