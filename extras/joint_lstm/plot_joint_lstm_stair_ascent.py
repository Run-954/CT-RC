"""Compare all held-out stair-ascent predictions without smoothing or selection."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from pipeline_final.metrics import compute_metrics


def plot_predictions(run_dir: Path, reference_dir: Path, output_dir: Path, audit_scripts: Path) -> None:
    """Plot all seven test cycles for every target; keep discontinuities visible."""
    sys.path.insert(0, str(audit_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    output_dir.mkdir(parents=True, exist_ok=True)
    # Figure contract: determine where the stair-ascent RMSE gain comes from,
    # using paired original/new predictions for all four subjects, no cropping.
    # Quantitative grid, Python only; raw predictions, editable PDF/SVG and PNG.
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7,
    })
    predictions = json.loads((reference_dir / "task3_to_5_family_predictions.json").read_text(encoding="utf-8"))["predictions"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 8.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.10, top=0.86, hspace=0.58, wspace=0.12)
    colors = {"Original LSTM-FT": "#3977A8", "Joint LSTM-FT": "#D26B38"}
    metrics_rows: list[dict] = []
    source_rows: list[pd.DataFrame] = []
    for row, subject in enumerate(["S014", "S015", "S016", "S017"]):
        arrays = np.load(run_dir / f"StairAscent_{subject}" / "predictions.npz")
        truth = arrays["y_true"].reshape(-1)
        joint = arrays["y_joint_ft"].reshape(-1)
        lengths = arrays["cycle_lengths"].astype(int)
        old = [r for r in predictions if r["scene"] == "StairAscent" and r["subject"] == subject and r["model"] == "LSTM-FT"]
        if len(old) != 1:
            raise ValueError(f"StairAscent/{subject}: expected exactly one original LSTM-FT record")
        original = np.asarray(old[0]["y_pred"], dtype=np.float32).reshape(-1)
        old_truth = np.asarray(old[0]["y_true"], dtype=np.float32).reshape(-1)
        if not np.allclose(truth, old_truth, rtol=0, atol=1e-5) or lengths.sum() != len(truth):
            raise ValueError(f"{subject}: target mismatch or inconsistent cycle lengths")
        time_s = np.arange(len(truth)) / 100.0
        ends = np.cumsum(lengths)
        starts = np.r_[0, ends[:-1]]
        cycle_ids = np.repeat(np.arange(1, len(lengths) + 1), lengths)
        source_rows.append(pd.DataFrame({"subject": subject, "test_cycle": cycle_ids, "concatenated_time_s": time_s,
            "is_evaluated": np.arange(len(truth)) >= 50, "knee_angle_deg": truth,
            "original_lstm_ft_deg": original, "joint_lstm_ft_deg": joint}))
        for col, (name, values) in enumerate([("Original LSTM-FT", original), ("Joint LSTM-FT", joint)]):
            ax = axes[row, col]
            metrics = compute_metrics(truth, values, skip_initial=50)
            metrics_rows.append({"subject": subject, "model": name, **metrics})
            # Do not connect the end of one independent step to the next step.
            for start, end in zip(starts, ends):
                ax.plot(time_s[start:end], truth[start:end], color="#222222", lw=1.15, zorder=3)
                ax.plot(time_s[start:end], values[start:end], color=colors[name], lw=1.1, zorder=4)
            for boundary in ends[:-1] / 100.0:
                ax.axvline(boundary, color="#B5B5B5", lw=0.55, ls=":", zorder=1)
            ax.axvspan(0, 0.5, color="#EEEEEE", zorder=0)
            ax.set_title(f"{subject}   RMSE {metrics['RMSE']:.2f} deg   R² {metrics['R2']:.3f}", loc="left", pad=7)
            # Include the original S015 overshoot above +50 deg, not just
            # the reference range; identical limits preserve the comparison.
            ax.set_ylim(-105, 65)
            ax.set_xlim(0, 10)
            ax.set_yticks([-90, -60, -30, 0, 30, 60])
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            if col == 0:
                ax.set_ylabel("Knee angle (deg)")
            if row == 3:
                ax.set_xlabel("Concatenated test-cycle time (s)")
    fig.suptitle("Stair ascent | Original and joint-pretrained LSTM-FT", y=0.987, fontsize=14)
    fig.text(0.29, 0.934, "Scene-specific pretraining + FT", ha="center", fontsize=11, weight="bold")
    fig.text(0.775, 0.934, "Joint pretraining + scene-specific FT", ha="center", fontsize=11, weight="bold")
    fig.legend(handles=[Line2D([0], [0], color="#222222", lw=1.4, label="Reference knee angle"),
                        *[Line2D([0], [0], color=color, lw=1.4, label=name) for name, color in colors.items()]],
               loc="upper center", bbox_to_anchor=(0.53, 0.918), ncol=3, frameon=False)
    fig.text(0.075, 0.023, "All 7 test cycles per subject shown. Dotted lines separate cycles; this is not a continuous bout.\n"
             "No smoothing or time shift. Gray region: first 0.5 s excluded from the reported metrics.", fontsize=9)
    stem = output_dir / "stair_ascent_original_vs_joint"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(stem) + ".alignment.json", strict=True)
    fig.savefig(str(stem) + ".png", dpi=300)
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".svg")
    plt.close(fig)
    pd.concat(source_rows, ignore_index=True).to_csv(output_dir / "source_data.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "figure_contract.json").write_text(json.dumps({
        "question": "Where does the stair-ascent error improvement arise?",
        "archetype": "quantitative grid", "backend": "python", "subjects": [14, 15, 16, 17],
        "data_rule": "All test cycles, all time points. No smoothing, shifting, rescaling or representative-case selection.",
        "metric_rule": "Existing evaluation: concatenate cycles and exclude the first 50 samples once.",
        "panels": "Rows stratify all target subjects; left/right give paired original/joint-pretraining controls.",
        "uncertainty": "Individual deterministic trajectories, one seed; no aggregate intervals apply.",
        "intentional_overlays": "Prediction/reference curve overlaps are the scientific comparison. Gray background marks unevaluated points.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results_final/joint_lstm_20261025_seed42"))
    parser.add_argument("--reference-dir", type=Path, default=Path("results_final/task3_to_6_aligned_full_with_rcfamily_n90"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures_final/joint_lstm_20261025_stair_ascent"))
    parser.add_argument("--audit-scripts", type=Path, default=Path.home() / ".codex/skills/nature-figure/scripts")
    args = parser.parse_args()
    plot_predictions(args.run_dir, args.reference_dir, args.output_dir, args.audit_scripts)
