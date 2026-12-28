from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_final.common.io_utils import load_json
from pipeline_final.plots.plot_subject_prediction_curves import (
    MODEL_COLORS,
    load_subject_series,
    resolve_window_indices,
)


OUTPUT_DIR = ROOT / "figures_final" / "paper-figures-Chinese"
RUN_DIR = ROOT / "results_final" / "task3_to_6_aligned_full_with_rcfamily_n90"
PANEL_A = RUN_DIR / "panels" / "task3_panel_a_merged_rcfamily_n90.json"
PANEL_B = RUN_DIR / "panels" / "task4_panel_b_merged_rcfamily_n90.json"
PANEL_C = RUN_DIR / "panels" / "task5_panel_c_merged_rcfamily_n90.json"
PREDICTIONS = RUN_DIR / "task3_to_5_family_predictions.json"
TASK7_SUMMARY = ROOT / "results_final" / "task7_accelerated_rc_cpu_singletrial" / "task7_accelerated_rc_summary.json"
SIMSUN_FONT = Path(r"C:\Windows\Fonts\simsun.ttc")

SCENES = ["LevelWalking", "SlopeAscent", "SlopeDescent", "StairAscent", "StairDescent"]
SCENE_ZH = {
    "LevelWalking": "平地行走",
    "SlopeAscent": "上坡",
    "SlopeDescent": "下坡",
    "StairAscent": "上楼",
    "StairDescent": "下楼",
}
TRIPTYCH_SCENES = ["LevelWalking", "SlopeAscent", "SlopeDescent"]
TRIPTYCH_WINDOWS = {
    "LevelWalking": (1.5, 3.5),
    "SlopeAscent": (0.5, 2.5),
    "SlopeDescent": (4.5, 6.5),
}

DISPLAY_NAMES = {
    "truth": "实测",
    "T-C-RC": "CT-RC",
    "TC-RC": "CT-RC",
    "RC": "RC",
    "LSTM": "LSTM",
    "LSTM-FT": "LSTM-FT",
    "TCN-LSTM": "TCN-LSTM",
    "TCN-LSTM-FT": "TCN-LSTM-FT",
}

COLORS = {
    "T-C-RC": "#5D88B3",
    "TC-RC": "#5D88B3",
    "RC": "#C7D9EC",
    "LSTM": "#CF6F6B",
    "LSTM-FT": "#E8A8A0",
    "TCN-LSTM": "#72A988",
    "TCN-LSTM-FT": "#B9D8C0",
}


def set_chinese_style() -> None:
    if SIMSUN_FONT.exists():
        font_manager.fontManager.addfont(str(SIMSUN_FONT))
    plt.rcParams.update(
        {
            "font.family": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "axes.linewidth": 1.6,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _style_bar_axes(ax: plt.Axes, show_xlabel: bool = True) -> None:
    ax.set_ylabel("RMSE(°)")
    ax.set_xticks(np.arange(len(SCENES)))
    ax.set_xticklabels([SCENE_ZH[scene] for scene in SCENES], rotation=0, ha="center")
    if show_xlabel:
        ax.set_xlabel("场景")
    ax.grid(axis="y", linestyle="-", linewidth=1.15, alpha=0.30, color="#80785E")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
        spine.set_color("black")
    ax.tick_params(axis="both", width=1.6, length=5.8, color="black")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def plot_rmse_chinese(output_path: Path) -> None:
    data_a = load_json(PANEL_A)
    data_b = load_json(PANEL_B)
    data_c = load_json(PANEL_C)
    models = ["T-C-RC", "RC", "LSTM", "LSTM-FT", "TCN-LSTM", "TCN-LSTM-FT"]
    data = {
        "T-C-RC": data_a["data"]["T-C-RC"],
        "RC": data_c["data"]["RC"],
        "LSTM": data_a["data"]["LSTM"],
        "LSTM-FT": data_b["data"]["LSTM-FT"],
        "TCN-LSTM": data_a["data"]["TCN-LSTM"],
        "TCN-LSTM-FT": data_b["data"]["TCN-LSTM-FT"],
    }

    set_chinese_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 17,
        }
    )
    fig, ax = plt.subplots(figsize=(12.8, 4.2), dpi=450)
    width = 0.15
    x = np.arange(len(SCENES))
    for idx, model in enumerate(models):
        means = [data[model][scene]["RMSE_mean"] for scene in SCENES]
        errs = [data[model][scene]["RMSE_std"] for scene in SCENES]
        offset = (idx - (len(models) - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            color=COLORS[model],
            edgecolor="black",
            linewidth=1.55,
            yerr=errs,
            ecolor="black",
            capsize=3.5,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
            zorder=3,
            label=DISPLAY_NAMES[model],
        )

    _style_bar_axes(ax)
    all_values = [data[model][scene]["RMSE_mean"] + data[model][scene]["RMSE_std"] for model in models for scene in SCENES]
    ax.set_ylim(0, max(all_values) * 1.15)
    legend = ax.legend(
        loc="upper center",
        ncol=len(models),
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
        handlelength=3.0,
        columnspacing=1.2,
        borderpad=0.58,
    )
    legend.get_frame().set_linewidth(1.8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=450, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_triptych_chinese(output_path: Path) -> None:
    set_chinese_style()
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 18,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 16,
            "axes.linewidth": 1.8,
        }
    )

    models = ["T-C-RC", "LSTM-FT", "TCN-LSTM-FT"]
    fig, axes = plt.subplots(len(TRIPTYCH_SCENES), 1, figsize=(12.5, 10.8), dpi=320, sharex=False)

    for idx, (ax, scene) in enumerate(zip(axes, TRIPTYCH_SCENES)):
        y_true, predictions = load_subject_series(PREDICTIONS, scene=scene, subject="S014", models=models)
        y_true = -1.0 * y_true
        predictions = {model: -1.0 * values for model, values in predictions.items()}
        start_sec, end_sec = TRIPTYCH_WINDOWS[scene]
        start_idx, end_idx = resolve_window_indices(
            y_true,
            sample_rate_hz=100.0,
            window_sec=3.0,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        x = np.arange(start_idx, end_idx, dtype=np.float32) / 100.0
        ax.plot(
            x,
            y_true[start_idx:end_idx],
            color=MODEL_COLORS["truth"],
            linewidth=9.2,
            solid_capstyle="round",
            alpha=0.95,
            label=DISPLAY_NAMES["truth"],
            zorder=1,
        )
        for model in models:
            ax.plot(
                x,
                predictions[model][start_idx:end_idx],
                color=MODEL_COLORS[model],
                linewidth=3.8 if model == "T-C-RC" else 3.2,
                solid_capstyle="round",
                label=DISPLAY_NAMES[model],
                zorder=2,
            )

        ax.text(-0.085, 1.01, f"（{chr(ord('a') + idx)}）", transform=ax.transAxes, fontsize=18, fontweight="bold")
        ax.text(0.012, 0.92, SCENE_ZH[scene], transform=ax.transAxes, fontsize=16, fontweight="semibold")
        ax.grid(True, linestyle="-", linewidth=1.0, alpha=0.26, color="#6E6A5E")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
            spine.set_color("black")
        ax.set_ylim(-20, 100)
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_ylabel("膝关节角度(°)")
        ax.set_xlabel("时间(s)" if idx == len(TRIPTYCH_SCENES) - 1 else "")

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.5,
        columnspacing=1.0,
        handletextpad=0.45,
    )
    legend.get_frame().set_linewidth(1.7)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.88, hspace=0.26, left=0.10, right=0.985, bottom=0.07)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_task7_chinese(output_path: Path) -> None:
    payload = load_json(TASK7_SUMMARY)
    target_models = ["TC-RC", "LSTM-FT", "TCN-LSTM-FT"]
    rows = [row for row in payload["rows"] if row["model"] in target_models]
    rows = sorted(rows, key=lambda row: target_models.index(row["model"]))

    set_chinese_style()
    colors_map = {"TC-RC": "#5D88B3", "LSTM-FT": "#CF6F6B", "TCN-LSTM-FT": "#72A988"}
    labels = [DISPLAY_NAMES[row["model"]] for row in rows]
    x = np.arange(len(labels))
    width = 0.35

    def compute_metrics(row: Dict) -> Tuple[float, float]:
        r2 = float(row["r2_value"])
        params_k = float(row["trainable_params"]) / 1000.0
        finetune_time_s = float(row.get("finetune_time_mean_sec") or row.get("train_time_mean_sec") or 1.0)
        log_params = np.log10(max(r2 / params_k if params_k > 0 else 0.0, 1e-10))
        log_time = np.log10(max(r2 / finetune_time_s if finetune_time_s > 0 else 0.0, 1e-10))
        return float(log_params), float(log_time)

    log_params_values: List[float] = []
    log_time_values: List[float] = []
    for row in rows:
        lp, lt = compute_metrics(row)
        log_params_values.append(lp)
        log_time_values.append(lt)

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=360)
    bars1 = ax.bar(
        x - width / 2,
        log_params_values,
        width=width,
        color=[colors_map[row["model"]] for row in rows],
        edgecolor="black",
        linewidth=1.1,
        zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2,
        log_time_values,
        width=width,
        color=[colors_map[row["model"]] for row in rows],
        edgecolor="black",
        linewidth=1.1,
        alpha=0.55,
        hatch="///",
        zorder=2,
    )

    max_val = max(log_params_values + log_time_values)
    for bar1, bar2, lp, lt in zip(bars1, bars2, log_params_values, log_time_values):
        ax.text(bar1.get_x() + bar1.get_width() / 2.0, bar1.get_height() + max_val * 0.03, f"{lp:.2f}", ha="center", va="bottom", fontsize=10.0)
        ax.text(bar2.get_x() + bar2.get_width() / 2.0, bar2.get_height() + max_val * 0.03, f"{lt:.2f}", ha="center", va="bottom", fontsize=10.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("得分")
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.24, zorder=0)
    handles = [
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=1.1),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=1.1, hatch="///"),
    ]
    ax.legend(handles, ["log(R$^2$/参数量(K))", "log(R$^2$/微调时间(s))"], loc="lower left", frameon=True, framealpha=1.0, edgecolor="black")
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color("black")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=360, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_rmse_chinese(OUTPUT_DIR / "rmse_1to13_train_14to17_test_chinese.png")
    plot_prediction_triptych_chinese(OUTPUT_DIR / "s014_prediction_triptych_chinese.png")
    plot_task7_chinese(OUTPUT_DIR / "task7_normalized_ratio_chinese.png")
    print(f"output_dir={OUTPUT_DIR}")
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
