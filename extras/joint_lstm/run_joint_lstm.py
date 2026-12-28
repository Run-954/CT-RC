"""Joint source-scene pretraining and independent subject/scene adaptation.

Uses the existing envelope loader, normalization, padding loss and evaluation
protocol so the intervention is limited to the source pretraining scope.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..common.io_utils import save_csv
from ..common.runtime import set_global_seed
from ..config import PipelineFinalConfig
from ..data import denormalize_y, get_mode_task_data
from ..metrics import compute_metrics
from ..models import LSTMWrapper


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def fit_and_record(model: LSTMWrapper, x: list[np.ndarray], y: list[np.ndarray],
                   x_val: list[np.ndarray], y_val: list[np.ndarray], directory: Path,
                   label: str) -> None:
    """Save epoch curves and best/last weights; fit restores the best weights."""
    directory.mkdir(parents=True, exist_ok=False)
    history: list[dict[str, int | float]] = []

    def record(epoch: int, train_loss: float, val_loss: float, is_best: bool) -> None:
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"{label}: nonfinite loss at epoch {epoch}")
        history.append({"epoch": epoch, "train_mse": train_loss, "selection_mse": val_loss})
        torch.save(model.model.state_dict(), directory / "last.pt")
        if is_best:
            torch.save(model.model.state_dict(), directory / "best.pt")
        write_json(directory / "curve.json", history)
        if epoch == 1 or epoch % 10 == 0:
            print(f"{label}: epoch={epoch} train_mse={train_loss:.6f} selection_mse={val_loss:.6f}", flush=True)

    model.fit(x, y, x_val, y_val, epoch_callback=record)
    write_json(directory / "training.json", {
        "epochs_completed": len(history), "best_epoch": int(np.argmin([r["selection_mse"] for r in history])) + 1,
        "train_time_sec": model.train_time, "params": model.params,
        "selection_source": "source validation subjects" if label == "pretrain" else "same adaptation data as fit (legacy protocol)",
    })


def run(args: argparse.Namespace) -> None:
    """Audit real cycle shapes, then optionally run the explicitly selected mode."""
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new --output: {output}")
    cfg = PipelineFinalConfig(data_root=args.data_root.resolve(), device=args.device)
    cfg.lstm_params = {**cfg.lstm_params, "epochs": args.epochs}
    cfg.random_seed = args.seed
    set_global_seed(cfg.random_seed)
    torch.set_num_threads(4)
    groups = [set(cfg.train_subjects), set(cfg.val_subjects), set(cfg.test_subjects)]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i)), "Subject split overlap"
    print("Loading all five source/validation/target scenes for audit", flush=True)
    modes = get_mode_task_data(cfg)
    if set(modes) != set(cfg.terrain_modes):
        raise ValueError(f"Expected modes {list(cfg.terrain_modes)}, got {list(modes)}")
    audit: dict[str, object] = {}
    for mode_id, md in modes.items():
        scene = cfg.terrain_modes[mode_id]
        pairs = [(md.x_train, md.y_train), (md.x_val, md.y_val)]
        if set(md.test) != set(cfg.test_subjects):
            raise ValueError(f"{scene}: missing target subjects: {set(cfg.test_subjects) - set(md.test)}")
        for subject_id, target in md.test.items():
            if not target["x_ft"] or not target["x_test"]:
                raise ValueError(f"{scene}/S{subject_id:03d}: empty adaptation/test split")
            pairs.extend([(target["x_ft"], target["y_ft"]), (target["x_test"], target["y_test"])])
        for xs, ys in pairs:
            if not xs or len(xs) != len(ys):
                raise ValueError(f"{scene}: empty or unpaired sequences")
            for index, (x, y) in enumerate(zip(xs, ys)):
                if x.ndim != 2 or x.shape[1] != 12 or y.shape != (len(x), 1):
                    raise ValueError(f"{scene}/cycle {index}: expected [T,12]/[T,1], got {x.shape}/{y.shape}")
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(f"{scene}/cycle {index}: nonfinite values")
        audit[scene] = {
            "source_cycles": len(md.x_train), "validation_cycles": len(md.x_val),
            "source_lengths": [min(map(len, md.x_train)), max(map(len, md.x_train))],
            "y_norm": asdict(md.y_norm),
            "targets": {f"S{s:03d}": {"ft_cycles": len(t["x_ft"]), "test_cycles": len(t["x_test"]),
                                           "ft_cycle_indices": [0, len(t["x_ft"])],
                                           "test_cycle_indices": [len(t["x_ft"]), len(t["x_full"])]}
                        for s, t in md.test.items()},
        }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "data_audit.json", audit)
    write_json(output / "resolved_config.json", {**asdict(cfg), "mode": args.mode,
               "ft_epochs": args.ft_epochs, "classification": "smoke" if args.mode == "smoke" else "single-seed exploratory",
               "preprocessing": "Existing EMGs_norm envelope; stride20; truncate to min length; train-only global target minmax",
               "risks": ["EMG upstream normalization fit scope/channel labels/filter settings unverified",
                         "Target cycle split may share a Trial/bout across adaptation and test",
                         "Padding contributes to MSE; retained for historical comparison",
                         "Adaptation selection uses adaptation training data; no independent validation"]})
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], text=True)
    write_json(output / "provenance.json", {"commit": commit, "dirty": bool(status.strip()), "status": status,
               "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.cuda.is_available(),
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    (output / "tracked_changes.patch").write_text(subprocess.check_output(["git", "diff", "HEAD"], text=True), encoding="utf-8")
    shutil.copy2(Path(__file__), output / "runner_source.py")
    if args.mode == "audit":
        print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
        return
    xs = [x for md in modes.values() for x in md.x_train]
    ys = [y for md in modes.values() for y in md.y_train]
    xv = [x for md in modes.values() for x in md.x_val]
    yv = [y for md in modes.values() for y in md.y_val]
    if args.mode == "smoke":
        xs, ys, xv, yv = xs[:2], ys[:2], xv[:2], yv[:2]
    set_global_seed(cfg.random_seed)
    base = LSTMWrapper(cfg.lstm_params, device=cfg.resolved_device())
    fit_and_record(base, xs, ys, xv, yv, output / "pretrain", "pretrain")
    rows: list[dict] = []
    for mode_id, md in modes.items():
        scene = cfg.terrain_modes[mode_id]
        for subject_id, target in md.test.items():
            label = f"{scene}_S{subject_id:03d}"
            x_ft, y_ft = target["x_ft"], target["y_ft"]
            x_test, y_test = target["x_test"], target["y_test"]
            if args.mode == "smoke":
                x_ft, y_ft, x_test, y_test = x_ft[:2], y_ft[:2], x_test[:2], y_test[:2]
            true = denormalize_y(np.concatenate(y_test), md.y_norm)
            predictions = {"Joint-LSTM": denormalize_y(base.predict(x_test), md.y_norm)}
            adapted = copy.deepcopy(base)
            adapted.params = {**cfg.lstm_params, "epochs": args.ft_epochs}
            fit_and_record(adapted, x_ft, y_ft, x_ft, y_ft, output / label, label)
            predictions["Joint-LSTM-FT"] = denormalize_y(adapted.predict(x_test), md.y_norm)
            np.savez_compressed(output / label / "predictions.npz", y_true=true,
                                y_joint=predictions["Joint-LSTM"], y_joint_ft=predictions["Joint-LSTM-FT"],
                                cycle_lengths=np.array(list(map(len, x_test))))
            for model_name, pred in predictions.items():
                rows.append({"scene": scene, "subject": f"S{subject_id:03d}", "model": model_name,
                             **compute_metrics(true, pred, cfg.skip_initial)})
            save_csv(output / "metrics.csv", rows, list(rows[0]))
            print(f"Completed {label}: {rows[-2:]}", flush=True)
            if args.mode == "smoke":
                break
        if args.mode == "smoke":
            break
    summary = []
    for model_name in ["Joint-LSTM", "Joint-LSTM-FT"]:
        for scene in cfg.terrain_modes.values():
            selected = [r for r in rows if r["model"] == model_name and r["scene"] == scene]
            if selected:
                summary.append({"scene": scene, "model": model_name, "n_subjects": len(selected),
                                **{m: float(np.mean([r[m] for r in selected])) for m in ["R2", "RMSE"]}})
    write_json(output / "summary.json", summary)
    write_json(output / "completion.json", {"status": "completed", "mode": args.mode, "cases": len(rows) // 2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["audit", "smoke", "train"], default="audit")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\FDUROP\2025Gait120"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--ft-epochs", type=int, default=400)
    options = parser.parse_args()
    if options.epochs < 1 or options.ft_epochs < 1:
        parser.error("epochs and ft-epochs must be positive")
    if options.mode == "smoke" and (options.epochs > 2 or options.ft_epochs > 2):
        parser.error("smoke requires --epochs <= 2 and --ft-epochs <= 2")
    run(options)
