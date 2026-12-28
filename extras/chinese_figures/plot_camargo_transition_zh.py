from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EXP_DIR = Path(__file__).resolve().parent
RUN_DIR = EXP_DIR / "camargo_ab0609_walk_descent_20260518_233023"
SUMMARY_DIR = RUN_DIR / "summary_three_models"
PAPER_DIR = EXP_DIR.parents[1] / "paper-figures"
WINDOW = 20
SAMPLE_RATE = 200.0


def load_best_switch():
    with open(SUMMARY_DIR / "ct_rc_window_ranking.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("ct_rc_window_ranking.csv is empty")
    return int(rows[0]["switch"])


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.edgecolor": "black",
            "axes.linewidth": 1.35,
            "axes.labelsize": 17,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
            "axes.unicode_minus": False,
        }
    )


def apply_chinese_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["SimSun", "NSimSun", "Microsoft YaHei", "DejaVu Serif"],
            "axes.edgecolor": "black",
            "axes.linewidth": 1.35,
            "axes.labelsize": 17,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
            "axes.unicode_minus": False,
        }
    )


def draw_figure(data, switch: int, summary_path: Path, paper_path: Path, chinese: bool = False):
    (apply_chinese_style if chinese else apply_style)()
    lo = switch - WINDOW
    hi = switch + WINDOW
    x = (np.arange(lo, hi) - switch) / SAMPLE_RATE

    if chinese:
        series = [
            ("实测", data["y_true"].reshape(-1), "#9e9e9e", "o", 54),
            ("RC", data["y_pred_rc"].reshape(-1), "#7f7f7f", "x", 42),
            ("CT-RC", data["y_pred_tcrc_residual_gate"].reshape(-1), "#4f81bd", "s", 38),
            ("LSTM-FT", data["y_pred_lstm_ft"].reshape(-1), "#d6605b", "^", 42),
        ]
        xlabel = "相对切换点时间 (s)"
        ylabel = "归一化膝关节角度"
    else:
        series = [
            ("Measured", data["y_true"].reshape(-1), "#9e9e9e", "o", 54),
            ("RC", data["y_pred_rc"].reshape(-1), "#7f7f7f", "x", 42),
            ("CT-RC", data["y_pred_tcrc_residual_gate"].reshape(-1), "#4f81bd", "s", 38),
            ("LSTM-FT", data["y_pred_lstm_ft"].reshape(-1), "#d6605b", "^", 42),
        ]
        xlabel = "Time relative to transition (s)"
        ylabel = "Normalized knee angle"

    fig, ax = plt.subplots(figsize=(9.2, 4.4), constrained_layout=True)
    ax.axvspan(x[0], 0.0, color="#e8f3ff", alpha=0.85, lw=0)
    ax.axvspan(0.0, x[-1], color="#fff0e6", alpha=0.85, lw=0)
    ax.axvline(0.0, color="black", linewidth=1.15, linestyle="--")

    for label, values, color, marker, size in series:
        y_window = values[lo:hi]
        pre_mask = x < 0.0
        post_mask = x >= 0.0
        ax.plot(x[pre_mask], y_window[pre_mask], color=color, linewidth=0.95, linestyle="--", alpha=0.72)
        ax.plot(x[post_mask], y_window[post_mask], color=color, linewidth=0.95, linestyle="--", alpha=0.72)
        kwargs = {
            "label": label,
            "color": color,
            "marker": marker,
            "s": size,
            "alpha": 0.92,
            "linewidths": 1.2,
        }
        if marker != "x":
            kwargs["edgecolors"] = "none" if marker == "o" else color
        ax.scatter(x, y_window, **kwargs)

    ax.set_xlabel(xlabel, labelpad=14)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#b0b0b0", alpha=0.45, linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=4, frameon=True, fancybox=False, edgecolor="black", framealpha=1.0)
    ax.set_xlim(x[0] - 0.5 / SAMPLE_RATE, x[-1] + 0.5 / SAMPLE_RATE)

    fig.savefig(summary_path, dpi=300)
    fig.savefig(paper_path, dpi=300)
    plt.close(fig)
    for path in [summary_path, paper_path]:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Failed to write {path}")


def main():
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    switch = load_best_switch()
    data = np.load(RUN_DIR / "results" / "predictions.npz")

    summary_path = SUMMARY_DIR / "figure_prediction_scatter_transition.png"
    paper_path = PAPER_DIR / "walk_descent_prediction_scatter_transition.png"
    draw_figure(data, switch, summary_path, paper_path, chinese=False)

    summary_zh_path = SUMMARY_DIR / "figure_prediction_scatter_transition_zh.png"
    paper_zh_path = PAPER_DIR / "walk_descent_prediction_scatter_transition_zh.png"
    draw_figure(data, switch, summary_zh_path, paper_zh_path, chinese=True)

    print(summary_path)
    print(paper_path)
    print(summary_zh_path)
    print(paper_zh_path)


if __name__ == "__main__":
    main()
