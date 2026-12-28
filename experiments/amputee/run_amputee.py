"""Run R4 clinical transfemoral amputee cross-population validation (Section 3.5, Table 3, Fig. 6).

Matches the exact R4 protocol:
  - 4 shared residual-limb sEMG channels (RF, VL, VM, BF) with N=270 virtual nodes -> 1,081 params
  - Gait120 hyperparameters transferred without re-tuning (alpha=0.9, theta=0.8, aperture=68.22, mu=0.129)
  - Per-subject calibration-only 99th-percentile sEMG scaling & HS1-HS6-only knee angle normalization
  - Compares zero-shot TDR/LSTM/TCN-LSTM, CT-RC (Within-AS, AS->AS LOAO, HS->AS), LSTM-FT, TCN-LSTM-FT.
"""
from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path
from time import perf_counter
from typing import Dict

import numpy as np
import torch
from sklearn.linear_model import Ridge

from ctrc import (
    TimeDelayedReservoir,
    benchmark_latency_ms,
    compute_conceptor,
    compute_nrmse_pct,
    prior_ridge_update,
    set_global_seed,
)
from ctrc.baselines import BatchFirstLSTMNet, TCNLSTMNet
from ctrc.utils import save_json

from .data import (
    AMPUTEE_SUBJECTS,
    SCENE_LABELS,
    SCENE_ORDER,
    SOURCE_SUBJECTS,
    load_amputee_cycles,
    resolve_amputee_root,
)

RC_CFG = {
    "n_channels": 4,
    "n_nodes_per_channel": 270,
    "theta": 0.8,
    "alpha": 0.9,
    "eta": 0.9,
    "gamma": 0.45,
    "mask_scale": 0.1,
    "lambda_reg": 0.01,
    "conceptor_aperture": 68.2190320772197,
    "transfer_mu": 0.12915496650148828,
    "seed": 42,
    "skip_initial": 20,
}

NN_CFG = {
    "LSTM": {"input_size": 4, "hidden_size": 128, "num_layers": 2, "output_size": 1, "lr": 1e-3, "batch_size": 16, "epochs": 400, "patience": 40, "clip": None},
    "TCN-LSTM": {"input_size": 4, "tcn_channels": [64, 64, 64, 64], "tcn_kernel_size": 5, "tcn_dropout": 0.2, "lstm_hidden_size": 256, "lstm_num_layers": 2, "lstm_dropout": 0.2, "output_size": 1, "lr": 1e-3, "batch_size": 16, "epochs": 300, "patience": 20, "clip": 1.0},
}


def _train_cycle_net(arch: str, x: np.ndarray, y: np.ndarray, device: str, source=None, omit_last: bool = False):
    cfg = NN_CFG[arch]
    torch.manual_seed(RC_CFG["seed"])
    if source is not None:
        model = copy.deepcopy(source).to(device)
    elif arch == "LSTM":
        model = BatchFirstLSTMNet(cfg["input_size"], cfg["hidden_size"], cfg["num_layers"], cfg["output_size"]).to(device)
    else:
        model = TCNLSTMNet(
            cfg["input_size"], cfg["tcn_channels"], cfg["tcn_kernel_size"], cfg["tcn_dropout"],
            cfg["lstm_hidden_size"], cfg["lstm_num_layers"], cfg["lstm_dropout"], cfg["output_size"],
        ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    inputs = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=device)
    skip = RC_CFG["skip_initial"]
    targets = torch.as_tensor(y[:, skip:], dtype=torch.float32, device=device)
    weights = torch.ones_like(targets)
    if omit_last:
        weights[-1, -1] = 0.0

    def loss_fn(bx, by, bw):
        res = model(bx).squeeze(-1)[:, skip:] - by
        return (res.square() * bw).sum() / bw.sum()

    best_loss, best_epoch = float("inf"), 0
    best_state = None
    t0 = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(x), device=device).split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(inputs[idx], targets[idx], weights[idx])
            loss.backward()
            if cfg["clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
        model.eval()
        with torch.inference_mode():
            score = float(loss_fn(inputs, targets, weights).item())
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= cfg["patience"]:
            break

    fit_s = perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model.cpu().eval(), fit_s, n_params


@torch.inference_mode()
def _predict_cycle_net(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    t = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32))
    return model.eval()(t).squeeze(-1).numpy()


def run_amputee_validation(data_root: Path, output_dir: Path, *, skip_deep: bool = False) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(RC_CFG["seed"], deterministic_torch=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records, scale = load_amputee_cycles(data_root)

    # Leakage-free per-subject calibration-only 99th-percentile sEMG scaling
    x_scaled = {}
    for subj in SOURCE_SUBJECTS:
        ref = np.concatenate([records[(subj, m)].x.reshape(-1, 4) for m in SCENE_ORDER], axis=0)
        sc = np.percentile(ref, 99, axis=0) + 1e-6
        for m in SCENE_ORDER:
            x_scaled[(subj, m)] = (records[(subj, m)].x / sc).astype(np.float32)
    for subj in AMPUTEE_SUBJECTS:
        ref = np.concatenate([records[(subj, m)].x[: records[(subj, m)].n_cal].reshape(-1, 4) for m in SCENE_ORDER], axis=0)
        sc = np.percentile(ref, 99, axis=0) + 1e-6
        for m in SCENE_ORDER:
            x_scaled[(subj, m)] = (records[(subj, m)].x / sc).astype(np.float32)

    res = TimeDelayedReservoir(
        n_channels=RC_CFG["n_channels"],
        n_nodes_per_channel=RC_CFG["n_nodes_per_channel"],
        eta=RC_CFG["eta"],
        gamma=RC_CFG["gamma"],
        alpha=RC_CFG["alpha"],
        theta=RC_CFG["theta"],
        mask_scale=RC_CFG["mask_scale"],
        seed=RC_CFG["seed"],
    )

    skip = RC_CFG["skip_initial"]
    st_src = {(s, m): res.transform_batch(list(x_scaled[(s, m)]), skip_initial=skip) for s in SOURCE_SUBJECTS for m in SCENE_ORDER}
    st_cal = {(s, m): res.transform_batch(list(x_scaled[(s, m)][: records[(s, m)].n_cal]), skip_initial=skip) for s in AMPUTEE_SUBJECTS for m in SCENE_ORDER}
    st_te = {(s, m): res.transform_batch(list(x_scaled[(s, m)][records[(s, m)].n_cal :]), skip_initial=0) for s in AMPUTEE_SUBJECTS for m in SCENE_ORDER}
    st_as_all = {(s, m): res.transform_batch(list(x_scaled[(s, m)]), skip_initial=skip) for s in AMPUTEE_SUBJECTS for m in SCENE_ORDER}

    # Source HS1-HS6 Conceptors, shared readout, and per-mode zero-shot TDR
    c_hs, zs_hs, ys_hs, tdr_w = {}, [], [], {}
    for m in SCENE_ORDER:
        xs = np.vstack([st_src[(s, m)] for s in SOURCE_SUBJECTS])
        ys = np.concatenate([scale.normalize(records[(s, m)].y_deg[:, skip:]).ravel() for s in SOURCE_SUBJECTS])
        rd = Ridge(alpha=RC_CFG["lambda_reg"], solver="cholesky").fit(xs, ys)
        tdr_w[m] = (rd.coef_.ravel(), float(rd.intercept_))
        c_hs[m] = compute_conceptor(xs, RC_CFG["conceptor_aperture"])
        zs_hs.append(xs @ c_hs[m].T)
        ys_hs.append(ys)
    rd_shared = Ridge(alpha=RC_CFG["lambda_reg"], solver="cholesky").fit(np.vstack(zs_hs), np.concatenate(ys_hs))
    w_src, b_src = rd_shared.coef_.ravel(), np.array([float(rd_shared.intercept_)])

    preds_all: Dict[tuple[str, str, str], np.ndarray] = {}
    ctrc_ft_times, ctrc_infer_ms = [], []

    for ts in AMPUTEE_SUBJECTS:
        for m in SCENE_ORDER:
            c = records[(ts, m)]
            n_te = c.x.shape[0] - c.n_cal
            xt = st_te[(ts, m)]

            wt, bt = tdr_w[m]
            preds_all[("TDR", ts, m)] = scale.degrees((xt @ wt + bt).reshape(n_te, 200))

            yc = scale.normalize(c.y_deg[: c.n_cal, skip:]).ravel()
            xc_raw = list(x_scaled[(ts, m)][: c.n_cal])
            t0 = perf_counter()
            xc_st = res.transform_batch(xc_raw, skip_initial=skip)
            if c.shared_endpoint:
                xc_st, yc = xc_st[:-1], yc[:-1]
            wc, bc = prior_ridge_update(xc_st @ c_hs[m].T, yc, w_src, b_src, RC_CFG["transfer_mu"])
            ctrc_ft_times.append(perf_counter() - t0)
            wc, bc_s = wc.ravel(), float(np.ravel(bc)[0])
            preds_all[("CT-RC", ts, m)] = scale.degrees(((xt @ c_hs[m].T) @ wc + bc_s).reshape(n_te, 200))

            x_one = x_scaled[(ts, m)][c.n_cal]
            ctrc_infer_ms.append(benchmark_latency_ms(lambda: (res.transform_trial(x_one) @ c_hs[m].T) @ wc + bc_s))

        # Within-AS (no source pretraining)
        y_cal_ref = np.concatenate([records[(ts, m)].y_deg[: records[(ts, m)].n_cal] for m in SCENE_ORDER])
        yn_w, yx_w = float(y_cal_ref.min()), float(y_cal_ref.max())
        c_w, zw, yw = {}, [], []
        for m in SCENE_ORDER:
            c = records[(ts, m)]
            c_w[m] = compute_conceptor(st_cal[(ts, m)], RC_CFG["conceptor_aperture"])
            zw.append(st_cal[(ts, m)] @ c_w[m].T)
            yw.append(((c.y_deg[: c.n_cal, skip:] - yn_w) / (yx_w - yn_w + 1e-6)).ravel())
        rd_w = Ridge(alpha=RC_CFG["lambda_reg"], solver="cholesky").fit(np.vstack(zw), np.concatenate(yw))
        for m in SCENE_ORDER:
            c = records[(ts, m)]
            n_te = c.x.shape[0] - c.n_cal
            yp = ((st_te[(ts, m)] @ c_w[m].T) @ rd_w.coef_.ravel() + float(rd_w.intercept_)).reshape(n_te, 200)
            preds_all[("CT-RC (Within-AS)", ts, m)] = yp * (yx_w - yn_w + 1e-6) + yn_w

        # AS->AS LOAO
        tr_as = [s for s in AMPUTEE_SUBJECTS if s != ts]
        y_as_ref = np.concatenate([records[(s, m)].y_deg for s in tr_as for m in SCENE_ORDER])
        yn_a, yx_a = float(y_as_ref.min()), float(y_as_ref.max())
        c_a, za, ya = {}, [], []
        for m in SCENE_ORDER:
            xs = np.vstack([st_as_all[(s, m)] for s in tr_as])
            ys = np.concatenate([((records[(s, m)].y_deg[:, skip:] - yn_a) / (yx_a - yn_a + 1e-6)).ravel() for s in tr_as])
            c_a[m] = compute_conceptor(xs, RC_CFG["conceptor_aperture"])
            za.append(xs @ c_a[m].T)
            ya.append(ys)
        rd_a = Ridge(alpha=RC_CFG["lambda_reg"], solver="cholesky").fit(np.vstack(za), np.concatenate(ya))
        wa_s, ba_s = rd_a.coef_.ravel(), np.array([float(rd_a.intercept_)])
        for m in SCENE_ORDER:
            c = records[(ts, m)]
            n_te = c.x.shape[0] - c.n_cal
            yc_a = ((c.y_deg[: c.n_cal, skip:] - yn_a) / (yx_a - yn_a + 1e-6)).ravel()
            wt_a, bt_a = prior_ridge_update(st_cal[(ts, m)] @ c_a[m].T, yc_a, wa_s, ba_s, RC_CFG["transfer_mu"])
            yp = ((st_te[(ts, m)] @ c_a[m].T) @ wt_a.ravel() + float(np.ravel(bt_a)[0])).reshape(n_te, 200)
            preds_all[("CT-RC (AS-prior)", ts, m)] = yp * (yx_a - yn_a + 1e-6) + yn_a

    all_models = ["TDR", "CT-RC (Within-AS)", "CT-RC", "CT-RC (AS-prior)"]
    efficiency: Dict[str, Dict] = {
        "CT-RC": {
            "params": RC_CFG["n_channels"] * RC_CFG["n_nodes_per_channel"] + 1,
            "ft_time_s": float(np.mean(ctrc_ft_times)),
            "infer_time_ms": float(np.mean(ctrc_infer_ms)),
        }
    }

    if not skip_deep:
        all_models = ["TDR", "LSTM", "TCN-LSTM", "CT-RC (Within-AS)", "CT-RC", "CT-RC (AS-prior)", "LSTM-FT", "TCN-LSTM-FT"]
        for arch in ("LSTM", "TCN-LSTM"):
            ft_name = f"{arch}-FT"
            ft_ts, inf_ts, n_params = [], [], 0
            for m in SCENE_ORDER:
                x_s = np.vstack([x_scaled[(s, m)] for s in SOURCE_SUBJECTS])
                y_s = scale.normalize(np.vstack([records[(s, m)].y_deg for s in SOURCE_SUBJECTS]))
                base, _, n_params = _train_cycle_net(arch, x_s, y_s, device=device)
                for ts in AMPUTEE_SUBJECTS:
                    c = records[(ts, m)]
                    preds_all[(arch, ts, m)] = scale.degrees(_predict_cycle_net(base, x_scaled[(ts, m)][c.n_cal :]))
                    ft_mod, ft_s, _ = _train_cycle_net(
                        arch,
                        x_scaled[(ts, m)][: c.n_cal],
                        scale.normalize(c.y_deg[: c.n_cal]),
                        device="cpu",
                        source=base,
                        omit_last=c.shared_endpoint,
                    )
                    ft_ts.append(ft_s)
                    x_te = x_scaled[(ts, m)][c.n_cal :]
                    preds_all[(ft_name, ts, m)] = scale.degrees(_predict_cycle_net(ft_mod, x_te))
                    inf_ts.append(benchmark_latency_ms(lambda: _predict_cycle_net(ft_mod, x_te[:1])))
            efficiency[ft_name] = {"params": n_params, "ft_time_s": float(np.mean(ft_ts)), "infer_time_ms": float(np.mean(inf_ts))}

    csv_rows = []
    summary = {"models": {}, "efficiency": efficiency}
    for mod in all_models:
        per_scen = {}
        for m in SCENE_ORDER:
            rmses, nrmses, r2s = [], [], []
            for ts in AMPUTEE_SUBJECTS:
                c = records[(ts, m)]
                mb = compute_nrmse_pct(c.y_deg[c.n_cal :, skip:], preds_all[(mod, ts, m)][:, skip:])
                rmses.append(mb["rmse_deg"])
                nrmses.append(mb["nrmse_pct"])
                r2s.append(mb["r2"])
                csv_rows.append({"model": mod, "subject": ts, "mode": m, "scenario": SCENE_LABELS[m], **mb})
            per_scen[m] = {
                "scenario": SCENE_LABELS[m],
                "rmse_deg": {"mean": float(np.mean(rmses)), "sd": float(np.std(rmses, ddof=1))},
                "nrmse_pct": {"mean": float(np.mean(nrmses)), "sd": float(np.std(nrmses, ddof=1))},
                "r2": {"mean": float(np.mean(r2s)), "sd": float(np.std(r2s, ddof=1))},
            }
        summary["models"][mod] = {
            "per_scenario": per_scen,
            "macro": {
                "rmse_deg": float(np.mean([per_scen[m]["rmse_deg"]["mean"] for m in SCENE_ORDER])),
                "nrmse_pct": float(np.mean([per_scen[m]["nrmse_pct"]["mean"] for m in SCENE_ORDER])),
                "r2_ex_u4": float(np.mean([per_scen[m]["r2"]["mean"] for m in SCENE_ORDER if m != "u4"])),
            },
        }

    save_json(output_dir / "amputee_v2_summary.json", summary)
    with (output_dir / "amputee_v2_per_subject.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clinical transfemoral amputee validation (Section 3.5).")
    parser.add_argument("--data-root", type=Path, default=None, help="Path to local clinical amputee dataset (FE23262I)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/amputee_validation"))
    parser.add_argument("--skip-deep", action="store_true", help="Run only CT-RC and TDR models (fast CPU check)")
    args = parser.parse_args()

    res = run_amputee_validation(resolve_amputee_root(args.data_root), args.output_dir, skip_deep=args.skip_deep)
    for mod, info in res["models"].items():
        m = info["macro"]
        print(f"{mod:18s} | Macro RMSE={m['rmse_deg']:.2f} deg | NRMSE={m['nrmse_pct']:.1f}% | 4-Mode R^2={m['r2_ex_u4']:.3f}")


if __name__ == "__main__":
    main()
