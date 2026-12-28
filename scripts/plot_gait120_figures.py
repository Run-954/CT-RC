"""Reproduce R4 Gait120 Figures 2, 3, 4, and 7 from curated artifacts/gait120/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts" / "gait120"
DEFAULT_OUT = REPO_ROOT / "outputs" / "figures"

SCENES = ["LevelWalking", "SlopeAscent", "SlopeDescent", "StairAscent", "StairDescent"]
SCENE_LABELS = {
    "LevelWalking": "Level walking",
    "SlopeAscent": "Slope ascent",
    "SlopeDescent": "Slope descent",
    "StairAscent": "Stair ascent",
    "StairDescent": "Stair descent",
}
COLORS = {
    "CT-RC": "#4E79A7",
    "TDR": "#B8D0E8",
    "LSTM": "#C85A53",
    "LSTM-FT": "#E8A8A0",
    "TCN-LSTM": "#599B76",
    "TCN-LSTM-FT": "#B3D5BF",
    "Measured": "#C6C6C6",
}


def set_jbe_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def plot_fig2(strict_sum: dict, data_a: dict, data_b: dict, data_c: dict, out_dir: Path) -> None:
    set_jbe_style()
    models = ["CT-RC", "TDR", "LSTM", "LSTM-FT", "TCN-LSTM", "TCN-LSTM-FT"]
    table = {
        "CT-RC": {s: {"mean": strict_sum["rmse"]["T-C-RC"][s], "std": strict_sum["rmse_std"]["T-C-RC"][s]} for s in SCENES},
        "TDR": {s: {"mean": data_c["data"]["RC"][s]["RMSE_mean"], "std": data_c["data"]["RC"][s]["RMSE_std"]} for s in SCENES},
        "LSTM": {s: {"mean": data_a["data"]["LSTM"][s]["RMSE_mean"], "std": data_a["data"]["LSTM"][s]["RMSE_std"]} for s in SCENES},
        "LSTM-FT": {s: {"mean": data_b["data"]["LSTM-FT"][s]["RMSE_mean"], "std": data_b["data"]["LSTM-FT"][s]["RMSE_std"]} for s in SCENES},
        "TCN-LSTM": {s: {"mean": data_a["data"]["TCN-LSTM"][s]["RMSE_mean"], "std": data_a["data"]["TCN-LSTM"][s]["RMSE_std"]} for s in SCENES},
        "TCN-LSTM-FT": {s: {"mean": data_b["data"]["TCN-LSTM-FT"][s]["RMSE_mean"], "std": data_b["data"]["TCN-LSTM-FT"][s]["RMSE_std"]} for s in SCENES},
    }

    fig, ax = plt.subplots(figsize=(6.7, 3.05), dpi=450)
    width = 0.135
    x = np.arange(len(SCENES))
    for idx, model in enumerate(models):
        means = [table[model][s]["mean"] for s in SCENES]
        stds = [table[model][s]["std"] for s in SCENES]
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax.bar(
            x + offset, means, width=width, color=COLORS[model], edgecolor="black", linewidth=0.75,
            yerr=stds, ecolor="black", capsize=2.0, error_kw={"elinewidth": 0.75, "capthick": 0.75},
            zorder=3, label=model,
        )

    ax.set_ylabel(r"$\mathit{RMSE}\ (^\circ)$")
    ax.set_xlabel("Walking scenario")
    ax.set_xticks(x)
    ax.set_xticklabels([SCENE_LABELS[s] for s in SCENES])
    ax.set_ylim(0, 24.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", linestyle="-", linewidth=0.55, alpha=0.35, color="#8C8C8C")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)
        spine.set_color("black")

    leg = ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=6, frameon=True, fancybox=False,
        edgecolor="black", framealpha=1.0, handlelength=1.6, columnspacing=0.9, handletextpad=0.4, borderpad=0.38,
    )
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / "fig2.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _find_pred(rows: list[dict], scene: str, subject: str, model: str) -> dict:
    for r in rows:
        if r["scene"] == scene and r["subject"] == subject and r["model"] == model:
            return r
    raise KeyError(f"Missing prediction for {scene}, {subject}, {model}")


def plot_fig3(strict_preds: dict, family_preds: dict, out_dir: Path) -> None:
    set_jbe_style()
    scenes = ["LevelWalking", "SlopeAscent", "SlopeDescent"]
    windows = {"LevelWalking": (1.5, 3.5), "SlopeAscent": (0.5, 2.5), "SlopeDescent": (4.5, 6.5)}

    fig, axes = plt.subplots(3, 1, figsize=(6.7, 5.55), dpi=450, sharex=False)
    for idx, (ax, scene) in enumerate(zip(axes, scenes)):
        r_ct = _find_pred(strict_preds["predictions"], scene, "S014", "T-C-RC")
        r_ls = _find_pred(family_preds["predictions"], scene, "S014", "LSTM-FT")
        r_tc = _find_pred(family_preds["predictions"], scene, "S014", "TCN-LSTM-FT")

        y_true = -1.0 * np.asarray(r_ct["y_true"], dtype=np.float32)
        y_ct = -1.0 * np.asarray(r_ct["y_pred"], dtype=np.float32)
        y_ls = -1.0 * np.asarray(r_ls["y_pred"], dtype=np.float32)
        y_tc = -1.0 * np.asarray(r_tc["y_pred"], dtype=np.float32)
        n_min = min(len(y_true), len(y_ct), len(y_ls), len(y_tc))

        s_sec, e_sec = windows[scene]
        s_idx = max(0, int(round(s_sec * 100)))
        e_idx = min(n_min, int(round(e_sec * 100)))
        t = np.arange(s_idx, e_idx, dtype=np.float32) / 100.0

        ax.plot(t, y_true[s_idx:e_idx], color=COLORS["Measured"], linewidth=3.8, solid_capstyle="round", label="Measured", zorder=1)
        ax.plot(t, y_ct[s_idx:e_idx], color=COLORS["CT-RC"], linewidth=1.65, solid_capstyle="round", label="CT-RC", zorder=4)
        ax.plot(t, y_ls[s_idx:e_idx], color=COLORS["LSTM"], linewidth=1.25, solid_capstyle="round", label="LSTM-FT", zorder=2)
        ax.plot(t, y_tc[s_idx:e_idx], color=COLORS["TCN-LSTM"], linewidth=1.25, solid_capstyle="round", label="TCN-LSTM-FT", zorder=3)

        ax.text(-0.10, 1.02, f"({chr(ord('a') + idx)})", transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")
        ax.text(0.015, 0.90, SCENE_LABELS[scene], transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="top", ha="left")
        ax.set_ylim(-15, 95)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_ylabel("Knee angle (°)")
        if idx == 2:
            ax.set_xlabel("Time (s)")
        ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.35, color="#8C8C8C")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(0.85)
            spine.set_color("black")

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=4, frameon=True,
        fancybox=False, edgecolor="black", framealpha=1.0, handlelength=2.2, columnspacing=1.2, borderpad=0.38,
    )
    leg.get_frame().set_linewidth(0.8)
    fig.subplots_adjust(top=0.915, bottom=0.08, left=0.11, right=0.985, hspace=0.28)
    fig.savefig(out_dir / "fig3.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / "fig3.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_fig4(strict_sum: dict, task7: dict, out_dir: Path) -> None:
    set_jbe_style()
    strict_ctrc_r2 = float(np.mean([strict_sum["r2"]["T-C-RC"][s] for s in SCENES]))
    target_order = ["TC-RC", "LSTM-FT", "TCN-LSTM-FT"]
    disp = {"TC-RC": "CT-RC", "LSTM-FT": "LSTM-FT", "TCN-LSTM-FT": "TCN-LSTM-FT"}
    col_map = {"TC-RC": COLORS["CT-RC"], "LSTM-FT": COLORS["LSTM"], "TCN-LSTM-FT": COLORS["TCN-LSTM"]}

    row_by_model = {r["model"]: r for r in task7["rows"]}
    labels, lp_vals, lt_vals, colors = [], [], [], []
    for m in target_order:
        r = row_by_model[m]
        r2 = strict_ctrc_r2 if m == "TC-RC" else float(r["r2_value"])
        params_k = float(r["trainable_params"]) / 1000.0
        ft_s = float(r["finetune_time_mean_sec"])
        labels.append(disp[m])
        lp_vals.append(float(np.log10(r2 / params_k)))
        lt_vals.append(float(np.log10(r2 / ft_s)))
        colors.append(col_map[m])

    fig, ax = plt.subplots(figsize=(4.4, 3.05), dpi=450)
    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax.bar(x - w / 2, lp_vals, width=w, color=colors, edgecolor="black", linewidth=0.8, zorder=3)
    bars2 = ax.bar(x + w / 2, lt_vals, width=w, color=colors, edgecolor="black", linewidth=0.8, alpha=0.58, hatch="///", zorder=3)
    ax.axhline(0.0, color="black", linewidth=0.85, zorder=4)

    for b, v in list(zip(bars1, lp_vals)) + list(zip(bars2, lt_vals)):
        va, dy = ("bottom", 0.08) if v >= 0 else ("top", -0.10)
        ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=8.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(-3.55, 1.90)
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.35, color="#8C8C8C")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)
        spine.set_color("black")

    handles = [
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=0.8),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=0.8, hatch="///"),
    ]
    leg = ax.legend(
        handles,
        [r"$\log_{10}(\mathit{R}^2 / \mathrm{Params\ (k)})$", r"$\log_{10}(\mathit{R}^2 / t_{\mathrm{ft}}\ \mathrm{(s)})$"],
        loc="upper right", frameon=True, fancybox=False, edgecolor="black", framealpha=1.0, fontsize=8.0, borderpad=0.35,
    )
    leg.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / "fig4.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def plot_fig7_hpo(task1: dict, hpo: dict, out_dir: Path) -> None:
    set_jbe_style()
    n_plot = [50, 90, 130, 170, 210]
    scene_colors = {
        "LevelWalking": "#1F77B4",
        "SlopeAscent": "#4CA3DD",
        "SlopeDescent": "#E07A5F",
        "StairAscent": "#3D9970",
        "StairDescent": "#8C564B",
    }
    scene_markers = {"LevelWalking": "o", "SlopeAscent": "^", "SlopeDescent": "s", "StairAscent": "D", "StairDescent": "P"}

    by_sn = {}
    for r in task1["rows"]:
        n_val = int(r["N_nodes_per_channel"])
        if n_val in n_plot:
            by_sn.setdefault((r["scene"], n_val), []).append(float(r["RMSE"]))

    fig = plt.figure(figsize=(6.7, 2.95), dpi=450)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.15], wspace=0.33, left=0.085, right=0.92, top=0.90, bottom=0.19)

    ax_a = fig.add_subplot(gs[0])
    for s in SCENES:
        ys = [float(np.mean(by_sn[(s, n)])) for n in n_plot]
        ax_a.plot(
            n_plot, ys, color=scene_colors[s], marker=scene_markers[s], markersize=4.8,
            markeredgecolor="black", markeredgewidth=0.65, linewidth=1.35, label=SCENE_LABELS[s],
        )

    ax_a.set_xlabel(r"$\mathit{N}$ (nodes/channel)")
    ax_a.set_ylabel(r"$\mathit{RMSE}\ (^\circ)$")
    ax_a.set_xticks(n_plot)
    ax_a.set_ylim(3.8, 15.8)
    ax_a.grid(True, linestyle="-", linewidth=0.5, alpha=0.35, color="#8C8C8C")
    ax_a.set_axisbelow(True)
    leg = ax_a.legend(
        loc="upper right", ncol=2, frameon=True, fancybox=False, edgecolor="black",
        framealpha=0.96, fontsize=7.6, handlelength=1.4, columnspacing=0.6, handletextpad=0.35, borderpad=0.28,
    )
    leg.get_frame().set_linewidth(0.75)
    ax_a.text(-0.17, 1.04, "(a)", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    ax_b = fig.add_subplot(gs[1])
    aps = hpo["grid"]["aperture"]
    mus = hpo["grid"]["mu"]
    mat = np.full((len(mus), len(aps)), np.nan, dtype=np.float64)
    for r in hpo["rows"]:
        if r["scene"] == "Overall":
            mat[int(r["i_mu"]), int(r["j_ap"])] = float(r["R2"])

    vmin = max(float(np.nanpercentile(mat, 5)), 0.0)
    vmax = float(np.nanmax(mat))
    im = ax_b.imshow(mat, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax)

    best_i_per_col = [int(np.nanargmax(mat[:, j])) for j in range(len(aps))]
    ax_b.plot(np.arange(len(aps)), best_i_per_col, color="white", linewidth=1.8, zorder=4)
    ax_b.scatter(np.arange(len(aps)), best_i_per_col, s=16, facecolor="white", edgecolor="#B22222", linewidth=0.85, zorder=5)

    best = hpo["best"]
    ax_b.scatter([int(best["j_ap"])], [int(best["i_mu"])], marker="*", s=120, facecolor="#FFD700", edgecolor="black", linewidth=0.75, zorder=6)

    xtick_idx = [0, 3, 6, 9]
    ax_b.set_xticks(xtick_idx)
    ax_b.set_xticklabels([f"{aps[j]:.0f}" for j in xtick_idx])
    ytick_idx = [0, 3, 6, 9]
    ax_b.set_yticks(ytick_idx)
    y_lbls = [
        rf"$10^{{{int(round(np.log10(mus[i])))}}}$" if abs(np.log10(mus[i]) - round(np.log10(mus[i]))) < 0.08 else f"{mus[i]:.3g}"
        for i in ytick_idx
    ]
    ax_b.set_yticklabels(y_lbls)
    ax_b.set_xlabel(r"$\alpha$")
    ax_b.set_ylabel(r"$\mu$")
    ax_b.text(-0.20, 1.04, "(b)", transform=ax_b.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    cbar = fig.colorbar(im, ax=ax_b, fraction=0.05, pad=0.035)
    cbar.set_label(r"$\mathit{R}^2$", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.0, width=0.75)
    cbar.outline.set_linewidth(0.8)

    for ax in (ax_a, ax_b):
        for spine in ax.spines.values():
            spine.set_linewidth(0.85)
            spine.set_color("black")

    fig.savefig(out_dir / "fig7_hpo.png", dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / "fig7_hpo.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def generate_gait120_figures(artifacts_dir: Path = DEFAULT_ARTIFACTS, out_dir: Path = DEFAULT_OUT) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    strict_sum = _load_json(artifacts_dir / "strict_final_summary.json")
    strict_preds = _load_json(artifacts_dir / "strict_ctrc_trc_predictions.json")
    data_a = _load_json(artifacts_dir / "task3_panel_a_merged_rcfamily_n90.json")
    data_b = _load_json(artifacts_dir / "task4_panel_b_merged_rcfamily_n90.json")
    data_c = _load_json(artifacts_dir / "task5_panel_c_merged_rcfamily_n90.json")
    family_preds = _load_json(artifacts_dir / "task3_to_5_family_predictions.json")
    task1 = _load_json(artifacts_dir / "task1_rc_search_summary.json")
    hpo = _load_json(artifacts_dir / "strict_hpo_summary.json")
    task7 = _load_json(artifacts_dir / "task7_accelerated_rc_summary.json")

    plot_fig2(strict_sum, data_a, data_b, data_c, out_dir)
    plot_fig3(strict_preds, family_preds, out_dir)
    plot_fig4(strict_sum, task7, out_dir)
    plot_fig7_hpo(task1, hpo, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce R4 Gait120 Figs. 2, 3, 4, and 7.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    generate_gait120_figures(args.artifacts_dir, args.output_dir)
    print(f"Saved Figs. 2, 3, 4, 7 -> {args.output_dir}")


if __name__ == "__main__":
    main()
