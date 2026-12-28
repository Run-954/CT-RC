"""Gait120 hyperparameter optimization (Section 4.1, Fig. 7a and Fig. 7b).

- Task 1 (Fig. 7a): Sweep virtual nodes N in {50, 90, 130, 170, 210} on 3 validation subjects (7:3 split).
- Task 2 (Fig. 7b): Strict 10x10 (aperture, mu) grid search trained on S001-S013 and evaluated
  exclusively on independent validation subjects S018-S020 (test subjects S014-S017 untouched).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import Ridge

from ctrc import TDRRegressor, TimeDelayedReservoir, compute_conceptor, compute_metrics, prior_ridge_update, set_global_seed
from ctrc.utils import save_json

from .config import Gait120Config, SCENES, TERRAIN_MODES, resolve_gait120_root
from .data import load_gait120_protocol, load_subject_mode, split_chronological


def run_node_search(data_root: Path, output_dir: Path, cfg: Gait120Config) -> Dict:
    n_grid = [50, 90, 130, 170, 210]
    rows: List[Dict] = []
    for n_nodes in n_grid:
        for mode_id, scene in TERRAIN_MODES.items():
            for sid in cfg.val_subjects:
                xs, ys = load_subject_mode(data_root, sid, mode_id)
                if not xs:
                    continue
                x_tr, y_tr, x_va, y_va = split_chronological(xs, ys, 0.7)
                y_arr = np.concatenate(y_tr, axis=0)
                y_min, y_max = float(y_arr.min()), float(y_arr.max())
                span = y_max - y_min + 1e-6
                y_tr_n = [(y - y_min) / span for y in y_tr]

                set_global_seed(cfg.random_seed)
                model = TDRRegressor(
                    n_channels=int(cfg.rc_params["n_channels"]),
                    n_nodes_per_channel=n_nodes,
                    eta=float(cfg.rc_params["eta"]),
                    gamma=float(cfg.rc_params["gamma"]),
                    alpha=float(cfg.rc_params["alpha"]),
                    theta=float(cfg.rc_params["theta"]),
                    lambda_reg=float(cfg.rc_params["lambda_reg"]),
                    use_global_rng=True,
                )
                model.fit(x_tr, y_tr_n)
                pred_deg = model.predict(x_va, adapted=False) * span + y_min
                true_deg = np.concatenate(y_va, axis=0)
                m = compute_metrics(true_deg, pred_deg, skip_initial=cfg.skip_initial)
                rows.append({"N_nodes_per_channel": n_nodes, "scene": scene, "subject": f"S{sid:03d}", **m})

    out = {"n_grid": n_grid, "rows": rows}
    save_json(output_dir / "task1_rc_search_summary.json", out)
    return out


def run_strict_hpo(data_root: Path, output_dir: Path, cfg: Gait120Config) -> Dict:
    set_global_seed(cfg.random_seed)
    mode_data = load_gait120_protocol(data_root, cfg)

    apertures = np.logspace(0.0, np.log10(2000.0), 10).tolist()
    mus = np.logspace(-4.0, 0.0, 10).tolist()

    # Precompute reservoir states once (reservoir is fixed across all aperture/mu pairs)
    res = TimeDelayedReservoir(
        n_channels=int(cfg.rc_params["n_channels"]),
        n_nodes_per_channel=int(cfg.rc_params["n_nodes_per_channel"]),
        eta=float(cfg.rc_params["eta"]),
        gamma=float(cfg.rc_params["gamma"]),
        alpha=float(cfg.rc_params["alpha"]),
        theta=float(cfg.rc_params["theta"]),
        use_global_rng=True,
    )

    train_states = {m: res.transform_batch(mode_data[m].x_train) for m in sorted(TERRAIN_MODES)}
    train_targets = {m: np.concatenate(mode_data[m].y_train, axis=0) for m in sorted(TERRAIN_MODES)}
    val_states = {}
    for m in sorted(TERRAIN_MODES):
        val_states[m] = {}
        for sid, split in mode_data[m].val_by_subject.items():
            val_states[m][sid] = {
                "x_ft": res.transform_batch(split["x_ft"]),
                "y_ft": np.concatenate(split["y_ft"], axis=0),
                "x_test": res.transform_batch(split["x_test"]),
                "y_test_deg": mode_data[m].y_norm.denormalize(np.concatenate(split["y_test"], axis=0)),
            }

    rows: List[Dict] = []
    best = {"R2": -1e9}

    for j_ap, ap in enumerate(apertures):
        conceptors = {m: compute_conceptor(train_states[m], ap) for m in sorted(TERRAIN_MODES)}
        z_src = np.vstack([train_states[m] @ conceptors[m].T for m in sorted(TERRAIN_MODES)])
        y_src = np.vstack([train_targets[m] for m in sorted(TERRAIN_MODES)])
        src_ridge = Ridge(alpha=float(cfg.rc_params["lambda_src"])).fit(z_src, y_src)

        for i_mu, mu in enumerate(mus):
            scene_r2s, scene_rmses = [], []
            for m in sorted(TERRAIN_MODES):
                scene = TERRAIN_MODES[m]
                c_mat = conceptors[m]
                s_r2, s_rmse = [], []
                for sid, d in val_states[m].items():
                    coef, intercept = prior_ridge_update(
                        d["x_ft"] @ c_mat.T, d["y_ft"], src_ridge.coef_, src_ridge.intercept_, mu
                    )
                    pred_norm = (d["x_test"] @ c_mat.T) @ coef.T + intercept
                    pred_deg = mode_data[m].y_norm.denormalize(pred_norm)
                    met = compute_metrics(d["y_test_deg"], pred_deg, skip_initial=cfg.skip_initial)
                    s_r2.append(met["R2"])
                    s_rmse.append(met["RMSE"])
                r2_m, rmse_m = float(np.mean(s_r2)), float(np.mean(s_rmse))
                scene_r2s.append(r2_m)
                scene_rmses.append(rmse_m)
                rows.append({"i_mu": i_mu, "j_ap": j_ap, "mu": mu, "aperture": ap, "scene": scene, "R2": r2_m, "RMSE": rmse_m})

            overall_r2 = float(np.mean(scene_r2s))
            overall_rmse = float(np.mean(scene_rmses))
            rows.append({"i_mu": i_mu, "j_ap": j_ap, "mu": mu, "aperture": ap, "scene": "Overall", "R2": overall_r2, "RMSE": overall_rmse})
            if overall_r2 > best["R2"]:
                best = {"i_mu": i_mu, "j_ap": j_ap, "mu": mu, "aperture": ap, "R2": overall_r2, "RMSE": overall_rmse}

    summary = {"grid": {"aperture": apertures, "mu": mus}, "best": best, "rows": rows}
    save_json(output_dir / "strict_hpo_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gait120 Task 1 (N search) and Task 2 (strict HPO).")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gait120_hpo"))
    parser.add_argument("--task", choices=["all", "nodes", "grid"], default="all")
    args = parser.parse_args()

    cfg = Gait120Config()
    data_root = resolve_gait120_root(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task in ("all", "nodes"):
        run_node_search(data_root, args.output_dir, cfg)
        print("Finished virtual node search (Fig. 7a).")
    if args.task in ("all", "grid"):
        res = run_strict_hpo(data_root, args.output_dir, cfg)
        print(f"Finished strict HPO (Fig. 7b): best={res['best']}")


if __name__ == "__main__":
    main()
