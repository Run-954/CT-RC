<div align="center">

# CT-RC: Conceptor-enhanced Transfer Reservoir Computing for sEMG-driven Gait Dynamics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Journal](https://img.shields.io/badge/Journal-Journal%20of%20Bionic%20Engineering-1B6CA8)](https://www.springer.com/journal/42235)

**Official PyTorch / Numba implementation of:**  
*Learning Human Gait Dynamics from sEMG: A Time-delayed Reservoir Computing Method*  
Run Zhou<sup>1</sup>, Xiaoxu Zhang<sup>1,2*</sup>, Yang Lv<sup>3</sup>, Jian Zhang<sup>3</sup>, Yang Song<sup>3</sup>, Jian Xu<sup>1</sup>  
<sup>1</sup>College of Intelligent Robotics and Advanced Manufacturing, Fudan University &nbsp;|&nbsp; <sup>2</sup>MOE Frontiers Center for Brain Science, Fudan University &nbsp;|&nbsp; <sup>3</sup>Ant Group

[English](README.md) · [简体中文](README_zh.md) · [Architecture Manifest](ARCHITECTURE.md) · [Reproduction Guide](REPRODUCE.md)

</div>

---

<p align="center">
  <img src="docs/assets/fig1_framework.png" alt="CT-RC Framework Schematic (Fig. 1)" width="90%">
</p>
<p align="center">
  <em>Fig. 1. Schematic of the Conceptor-enhanced Transfer Reservoir Computing (CT-RC) framework: multichannel sEMG encoding via a Mackey–Glass Time-Delayed Reservoir (TDR), mode-specific Conceptor subspace projection with unified readout, and closed-form source-prior ridge transfer.</em>
</p>

## Highlights

- **Lightweight Delay-Line Dynamics (Sec. 2.2):** Encodes multichannel sEMG into a 1,080-dimensional nonlinear temporal state space using a single Mackey–Glass delay node (`alpha = 0.9, theta = 0.8, eta = 0.9, gamma = 0.45`), requiring only **1,081 trainable readout parameters** (99.5% fewer than LSTM, 99.9% fewer than TCN–LSTM).
- **Single-Reservoir Multi-Mode Sharing & Soft Switching (Sec. 2.3 & 3.4):** Mode-specific Conceptor matrices isolate compact ~42.5-D subspaces inside a shared ~46.3-D neuromuscular manifold, enabling one unified readout across 5 walking modes and residual-gated soft transitions that slash boundary jumps by **93.7%–96.4%** (down to **0.46°**) and RMS jerk by **96.5%–98.8%**.
- **Millisecond Closed-Form Personalization (Sec. 2.4 & 3.3):** Source-prior ridge adaptation updates the readout in **0.03 s** on CPU (**>600× faster** than deep-network fine-tuning) with **2.69 ms** single-trial inference latency.
- **Clinical Cross-Population Generalization (Sec. 3.5):** Transfers directly from 6 healthy subjects (`HS1–HS6`) to 3 unilateral transfemoral amputees (`AS1–AS3`) using only **4 residual-limb thigh muscles** (`RF, VL, VM, BF`, `N = 270`, zero hyperparameter re-tuning), achieving **7.71°** macro RMSE (**5.88° / 9.3% NRMSE** in level walking) in **0.055 s** on CPU.

---

## Key Results Summary

### 1. Gait120 Five-Scenario Benchmark & Efficiency (Sec. 3.2–3.3, Table 2, Figs. 2–4)
*Strict subject-level 3-way split: Train `S001–S013`, Val `S018–S020` (`alpha = 68.22, mu = 0.129`), Test `S014–S017` (30% chronological calibration / 70% test).*

| Model | Level (°) | Slope Asc. (°) | Slope Desc. (°) | Stair Asc. (°) | Stair Desc. (°) | Macro RMSE (°) | Macro $R^2$ | Trainable Params | CPU FT Time | CPU Infer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TDR (zero-shot)** | 9.91 | 10.67 | 12.11 | 11.49 | 17.87 | 12.41 | 0.546 | 1,081 | — | 2.69 ms |
| **LSTM (zero-shot)** | 10.58 | 8.57 | 13.44 | 10.85 | 15.52 | 11.79 | 0.562 | 204,929 | — | 11.66 ms |
| **TCN–LSTM (zero-shot)** | 9.40 | 7.62 | 12.01 | 10.61 | 13.42 | 10.61 | 0.654 | 1,005,377 | — | 15.87 ms |
| **CT-RC (Proposed)** | **5.82 ± 0.90** | **6.93 ± 1.51** | **8.87 ± 2.13** | **7.15 ± 0.86** | **10.31 ± 2.92** | **7.82** | **0.839** | **1,081** | **0.03 s** | **2.69 ms** |
| **LSTM-FT** | 5.83 | 6.53 | 8.21 | 8.61 | 7.21 | 7.28 | 0.822 | 204,929 | 33.35 s | 11.66 ms |
| **TCN–LSTM-FT** | 3.74 | 4.90 | 5.85 | 5.16 | 7.27 | 5.38 | 0.916 | 1,005,377 | 20.67 s | 15.87 ms |

### 2. Continuous Terrain Transitions on Camargo Subject 6 (Sec. 3.4, Fig. 5)
*Level walking → slope descent (`ramp_5`), zero hyperparameter re-tuning from Gait120.*

| Model | Overall RMSE (°) ↓ | Overall $R^2$ ↑ | Boundary Jump (°) ↓ | Transition RMS Jerk ($\times 10^7\ ^\circ/\text{s}^3$) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Adapted TDR (hard switch)** | 7.57 | 0.870 | 7.33 | 2.49 |
| **LSTM-FT (hard switch)** | 5.85 | 0.923 | 12.83 | 7.37 |
| **CT-RC (residual-gated soft switch)** | **7.02** | **0.889** | **0.46 (−93.7% to −96.4%)** | **0.09 (−96.5% to −98.8%)** |

### 3. Cross-Population Validation on Transfemoral Amputees (Sec. 3.5, Table 3, Fig. 6)
*Ethics `FE23262I`: 6 healthy source (`HS1–HS6`) → 3 unilateral transfemoral amputees (`AS1–AS3`), 4 residual-limb muscles (`RF, VL, VM, BF`), `N = 270` (1,081 params).*

| Model | Level (°) | Macro RMSE (°) | 4-Mode $R^2$ | Params | CPU FT / Infer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TDR / LSTM / TCN–LSTM (zero-shot)** | 16.76–26.15 | 21.82–23.13 | −1.366 to −1.017 | 1,081–1,002,305 | — |
| **CT-RC (Within-AS)** | 6.57 ± 2.26 | 8.15 | 0.694 | 1,081 | 0.055 s / 3.97 ms |
| **CT-RC (AS→AS LOAO)** | 5.96 ± 1.37 | 8.20 | 0.638 | 1,081 | 0.055 s / 3.97 ms |
| **CT-RC (HS→AS, Proposed)** | **5.88 ± 0.94** | **7.71** | **0.662** | **1,081** | **0.055 s / 3.97 ms** |
| **LSTM-FT (HS→AS)** | 8.15 ± 4.61 | 9.15 | 0.415 | 200,833 | 22.27 s / 7.05 ms |
| **TCN–LSTM-FT (HS→AS)** | 3.72 ± 0.71 | 6.65 | 0.667 | 1,002,305 | 17.30 s / 11.10 ms |

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/<your-username>/CT-RC.git
cd CT-RC
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### 2. Fast Mode: Reproduce All Paper Figures (Figs. 1–7) & Verify Every Number (~15 s)

No raw datasets are required—compact curated R4 outputs (~11 MB) are bundled in `artifacts/`:

```bash
python scripts/reproduce_all_figures.py
```

This single command:
1. Audits all **32 headline numerical values** from the R4 manuscript against `artifacts/` (`scripts/verify_paper_numbers.py`).
2. Regenerates all publication-grade 450 DPI PNG and vector PDF figures (`fig1`, `fig2`, `fig3`, `fig4`, `fig5`, `fig6_amputee`, `fig7_hpo`) into `outputs/figures/`.

### 3. Minimal Python API Usage

```python
import numpy as np
from ctrc import CTRCModel

# 12-channel sEMG, N=90 virtual nodes -> 1,081 trainable readout parameters
model = CTRCModel(n_channels=12, n_nodes_per_channel=90, aperture=68.22, mu=0.129)

# 1) Source-domain multi-mode training (Conceptors + unified readout)
model.fit_multi_mode(x_source_by_mode, y_source_by_mode)

# 2) Closed-form few-shot adaptation on a new target subject (~0.03 s on CPU)
model.adapt_mode(x_target_cal, y_target_cal, mode="LevelWalking")
y_pred = model.predict_mode(x_target_test, mode="LevelWalking")

# 3) Continuous residual-gated soft switching across terrain transitions
y_trans, soft_weights = model.predict_transition(
    emg_continuous, mode_from="walk_rampdescent", mode_to="rampdescent"
)
```

---

## Paper-to-Code Manifest

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete file-by-file breakdown and [REPRODUCE.md](REPRODUCE.md) for full end-to-end CLI commands.

| Manuscript Element | Description | Experiment Script (End-to-End) | Figure / Verification Script | Curated Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Sec. 2.2–2.4** | TDR, Conceptors, Prior-Ridge Transfer | `src/ctrc/{tdr,conceptor,transfer,models}.py` | `tests/test_ctrc_core.py` | — |
| **Fig. 1** | CT-RC framework schematic | — | `scripts/plot_fig1_framework.py` | `artifacts/fig1_assets/` |
| **Sec. 3.2, Figs. 2–3** | Gait120 5-scenario accuracy & S014 curves | `experiments/gait120/run_strict_ctrc.py`, `run_baselines.py` | `scripts/plot_gait120_figures.py` | `artifacts/gait120/strict_*.json` |
| **Sec. 3.3, Table 2, Fig. 4** | Parameter & CPU fine-tuning efficiency | `experiments/gait120/run_efficiency.py` | `scripts/plot_gait120_figures.py` | `artifacts/gait120/task7_*.json` |
| **Sec. 3.4, Fig. 5** | Camargo continuous walk→descent transition | `experiments/camargo/run_transition.py` | `scripts/plot_fig5_camargo.py` | `artifacts/camargo/predictions_r3.npz` |
| **Sec. 3.5, Table 3, Fig. 6** | Transfemoral amputee validation (`FE23262I`) | `experiments/amputee/run_amputee.py` | `scripts/plot_fig6_amputee.py` | `artifacts/amputee/amputee_v2_*` |
| **Sec. 4.1, Fig. 7** | Virtual nodes $N$ & strict $(\alpha,\mu)$ HPO | `experiments/gait120/run_hpo.py` | `scripts/plot_gait120_figures.py` | `artifacts/gait120/strict_hpo_summary.json` |
| **Sec. 4.2** | Conceptor spectral & EMG consistency analysis | `experiments/gait120/analyze_conceptor.py`, `analyze_emg_consistency.py` | `scripts/verify_paper_numbers.py` | `artifacts/gait120/gait120_conceptor_readout_stats.json` |

---

## Repository Structure

```text
CT-RC/
├── src/ctrc/              # Unified core library (TDR, Conceptor, Transfer, Baselines, Metrics)
├── experiments/
│   ├── gait120/           # Gait120 strict 3-way split, HPO, baselines, efficiency, spectral analysis
│   ├── camargo/           # Camargo 100 Hz continuous transition + MATLAB CSV exporter
│   └── amputee/           # 4-channel residual-limb cross-population validation (N=270)
├── scripts/               # Single-command Figs. 1-7 reproduction & R4 numerical audit
├── artifacts/             # Compact curated JSON/CSV/NPZ outputs for fast figure reproduction
├── docs/assets/           # Rendered Fig. 1 banner for README
├── extras/                # Non-R4 supplementary scripts (Chinese plots & joint-LSTM check)
└── tests/                 # Automated pytest suite for core math and R4 artifact parity
```

---

## Data Availability & Ethics

1. **Gait120 (Public):** Boo et al., *Scientific Data* 12, 1023 (2025). Download the public dataset and set `GAIT120_DATA_ROOT` or pass `--data-root`.
2. **Camargo et al. (Public):** Camargo et al., *Journal of Biomechanics* 119, 110320 (2021). Export `AB06–AB09` `.mat` archives via `experiments/camargo/matlab/export_camargo_subjects.m` and set `CAMARGO_CACHE_ROOT`.
3. **Clinical Amputee Dataset (Restricted, Ethics `FE23262I`):** Approved by the Ethics Committee of Fudan University (`FE23262I`). Raw clinical sEMG recordings are **not** included in this repository. Only aggregated evaluation tables and de-identified representative knee-angle trajectories (`AS1` level walking & slope ascent) needed to reproduce Fig. 6 and Table 3 are provided in `artifacts/amputee/`. Full clinical data are available upon reasonable request to the corresponding author (`zhangxiaoxu@fudan.edu.cn`).

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{zhou2026ctrc,
  title   = {Learning Human Gait Dynamics from sEMG: A Time-delayed Reservoir Computing Method},
  author  = {Zhou, Run and Zhang, Xiaoxu and Lv, Yang and Zhang, Jian and Song, Yang and Xu, Jian},
  journal = {Journal of Bionic Engineering},
  year    = {2026},
  note    = {Manuscript JBEN-D-26-00808 (Revision 4)}
}
```

## Acknowledgements

This work was supported by the National Natural Science Foundation of China (Grant Nos. 12532002, 12372065, U2441202) and the Open Fund Program of Ant Group (Grant No. 2025092893535).

## License

This project is released under the [MIT License](LICENSE).
