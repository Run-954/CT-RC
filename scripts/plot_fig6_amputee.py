"""Reproduce R4 Figure 6: Cross-population validation on three unilateral transfemoral amputees."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts" / "amputee"
DEFAULT_OUT = REPO_ROOT / "outputs" / "figures"

SCENE_ORDER = ["S4x0", "ascent", "descent", "u4", "d4"]
SCENE_LABELS = {
    "S4x0": "Level walking",
    "ascent": "Slope ascent",
    "descent": "Slope descent",
    "u4": "Stair ascent",
    "d4": "Stair descent",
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
            "axes.titlesize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 8.0,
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


def generate_fig6(artifacts_dir: Path = DEFAULT_ARTIFACTS, out_dir: Path = DEFAULT_OUT) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((artifacts_dir / "amputee_v2_summary.json").read_text(encoding="utf-8"))
    npz = np.load(artifacts_dir / "preds_plot.npz")

    set_jbe_style()
    fig = plt.figure(figsize=(6.7, 5.45), dpi=450)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.0], hspace=0.47, left=0.095, right=0.985, top=0.91, bottom=0.085)

    # Panel (a): 6-model grouped RMSE bar chart across AS1-AS3
    ax_a = fig.add_subplot(outer[0])
    bar_models = ["CT-RC", "TDR", "LSTM", "LSTM-FT", "TCN-LSTM", "TCN-LSTM-FT"]
    x = np.arange(len(SCENE_ORDER))
    w = 0.135
    for idx, m in enumerate(bar_models):
        means = [summary["models"][m]["per_scenario"][s]["rmse_deg"]["mean"] for s in SCENE_ORDER]
        sds = [summary["models"][m]["per_scenario"][s]["rmse_deg"]["sd"] for s in SCENE_ORDER]
        off = (idx - (len(bar_models) - 1) / 2.0) * w
        ax_a.bar(
            x + off, means, width=w, color=COLORS[m], edgecolor="black", linewidth=0.75,
            yerr=sds, ecolor="black", capsize=2.0, error_kw={"elinewidth": 0.72, "capthick": 0.72},
            zorder=3, label=m,
        )
    max_bar = max(
        summary["models"][m]["per_scenario"][s]["rmse_deg"]["mean"] + summary["models"][m]["per_scenario"][s]["rmse_deg"]["sd"]
        for m in bar_models for s in SCENE_ORDER
    )
    step = 10 if max_bar <= 48 else 15
    top_y = max(step * 4, int(np.ceil((max_bar + 3.0) / step) * step))
    ax_a.set_ylabel(r"$\mathit{RMSE}\ (^\circ)$")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SCENE_LABELS[s] for s in SCENE_ORDER])
    ax_a.set_ylim(0, top_y)
    ax_a.set_yticks(np.arange(0, top_y + 1, step))
    ax_a.grid(axis="y", color="#B8B8B8", alpha=0.4, linewidth=0.55)
    ax_a.set_axisbelow(True)
    leg_a = ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=6, frameon=True, fancybox=False,
        edgecolor="black", framealpha=1.0, handlelength=1.4, columnspacing=0.85, handletextpad=0.35, borderpad=0.32,
    )
    leg_a.get_frame().set_linewidth(0.8)
    ax_a.text(-0.11, 1.06, "(a)", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel (b): Representative amputee AS1 trajectories (2 consecutive held-out cycles each)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.16)
    show_modes = [("S4x0", "AS1 — Level walking"), ("ascent", "AS1 — Slope ascent")]
    axes_b = []
    for j, (mode, title) in enumerate(show_modes):
        ax = fig.add_subplot(bot_gs[j])
        axes_b.append(ax)
        t_pct = np.linspace(0, 200, 400, endpoint=False)
        ax.axvspan(0, 10, color="#EEEEEE", lw=0, zorder=0, label="Warm-up" if j == 0 else None)
        ax.axvspan(100, 110, color="#EEEEEE", lw=0, zorder=0)
        ax.axvline(100, color="#777777", linestyle="--", linewidth=0.7, zorder=1)

        yt = npz[f"{mode}__y_true"].reshape(-1)
        ax.plot(t_pct, yt, color=COLORS["Measured"], linewidth=3.4, solid_capstyle="round", label="Measured" if j == 0 else None, zorder=2)

        for mk, ls, lw, col in [
            ("CT-RC", "-", 1.55, COLORS["CT-RC"]),
            ("LSTM-FT", "--", 1.25, COLORS["LSTM"]),
            ("TCN-LSTM-FT", ":", 1.35, COLORS["TCN-LSTM"]),
        ]:
            yp = npz[f"{mode}__{mk}"].reshape(2, 200)
            for c_idx in (0, 1):
                seg_t = t_pct[c_idx * 200 + 20 : (c_idx + 1) * 200]
                seg_y = yp[c_idx, 20:]
                ax.plot(
                    seg_t, seg_y, color=col, linestyle=ls, linewidth=lw,
                    label=mk if (j == 0 and c_idx == 0) else None, zorder=4 if mk == "CT-RC" else 3,
                )

        ax.set_title(title, fontsize=9.0, pad=5)
        ax.set_xlabel("Gait cycle (%)")
        if j == 0:
            ax.set_ylabel("Knee angle (°)")
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.set_ylim(-45, 58)
        ax.set_yticks([-40, -20, 0, 20, 40])
        ax.grid(True, color="#C0C0C0", alpha=0.4, linewidth=0.5)
        ax.set_axisbelow(True)

    handles, labels = axes_b[0].get_legend_handles_labels()
    order = ["Measured", "CT-RC", "LSTM-FT", "TCN-LSTM-FT", "Warm-up"]
    h_map = dict(zip(labels, handles))
    fig.legend(
        [h_map[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.54, 0.502),
        ncol=5, frameon=False, handlelength=1.9, columnspacing=1.0, handletextpad=0.35,
    )
    axes_b[0].text(-0.23, 1.18, "(b)", transform=axes_b[0].transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    for ax in [ax_a] + axes_b:
        for sp in ax.spines.values():
            sp.set_linewidth(0.85)
            sp.set_color("black")

    png_path = out_dir / "fig6_amputee.png"
    fig.savefig(png_path, dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / "fig6_amputee.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce R4 Fig. 6 amputee validation figure.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = generate_fig6(args.artifacts_dir, args.output_dir)
    print(f"Saved Fig. 6 -> {out}")


if __name__ == "__main__":
    main()
