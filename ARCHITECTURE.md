# Project Architecture & File Manifest (`CT-RC`)

This document provides the complete architectural overview and file-by-file manifest for the open-source **CT-RC** repository, strictly aligned with **Revision 4 (R4)** of *Learning Human Gait Dynamics from sEMG: A Time-delayed Reservoir Computing Method* (*Journal of Bionic Engineering*, JBEN-D-26-00808).

---

## 1. High-Level Architectural Design

The repository follows a **three-layer modular research-engineering architecture**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Reproducible Figures, Tables & Verification (scripts/ + tests/)│
│  - Single-command Figs. 1-7 rendering (450 DPI PNG + vector PDF/SVG)    │
│  - Automated 32-metric R4 numerical audit against curated artifacts/    │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Dataset-Specific Experiment Pipelines (experiments/)           │
│  - experiments/gait120/  (Sec. 3.2-3.3, 4.1-4.2; Table 2; Figs. 2,3,4,7)│
│  - experiments/camargo/  (Sec. 3.4; Fig. 5; + MATLAB CSV exporter)      │
│  - experiments/amputee/  (Sec. 3.5; Table 3; Fig. 6; Ethics FE23262I)   │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Unified Core Library (src/ctrc/)                               │
│  - Zero dataset hardcoding, shared across all three experimental suites │
│  - Numba-accelerated Mackey-Glass TDR, Conceptors, Prior-Ridge & RLS,   │
│    PyTorch LSTM & TCN-LSTM baselines, accuracy & continuity metrics     │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Engineering Principles
1. **Single Source of Truth for Algorithms (`src/ctrc/`):** Eliminates duplicated reservoir/Conceptor/baseline implementations across the original three workspaces (`Gait120`, `Gait-Consistent`, `Gait9`) while preserving bit-for-bit mathematical equivalence with R4.
2. **Zero Hardcoded Local Paths:** All dataset roots are resolved strictly via CLI flags (`--data-root`, `--cache-dir`) or environment variables (`GAIT120_DATA_ROOT`, `CAMARGO_CACHE_ROOT`, `AMPUTEE_DATA_ROOT`).
3. **Dual-Mode Reproducibility:**
   - *Fast Mode* (~15 s, no raw datasets): uses compact curated files in `artifacts/` (~11 MB total) to verify every R4 number and regenerate all Figs. 1–7.
   - *Full End-to-End Mode*: runs full training, HPO, benchmarking, and analysis from raw datasets.
4. **Strict Separation of Non-R4 Extras (`extras/`):** Chinese-language presentation plots and the supplementary `joint_lstm` diagnostic experiment are isolated under `extras/` so the main codebase maps 1:1 to the published English manuscript.

---

## 2. Complete Directory & File Manifest

### A. Root Documentation & Package Configuration

| Path | Role |
| :--- | :--- |
| `README.md` | Primary English GitHub homepage (Fig. 1 banner, badges, headline results tables, quickstart, API snippet, paper-to-code manifest, ethics & BibTeX). |
| `README_zh.md` | Concise Chinese companion README. |
| `ARCHITECTURE.md` | This architecture overview and complete file manifest. |
| `REPRODUCE.md` | Step-by-step reproduction commands for both Fast Mode and End-to-End Mode. |
| `LICENSE` | MIT open-source license. |
| `pyproject.toml` | PEP 621 package metadata enabling `pip install -e .` and `pytest` discovery. |
| `requirements.txt` | Core Python dependencies (`numpy`, `scipy`, `pandas`, `scikit-learn`, `torch`, `numba`, `matplotlib`, `Pillow`, `h5py`, `pytest`). |
| `.gitignore` | Excludes local virtual environments, `outputs/`, raw datasets, checkpoints, and cache files. |

### B. Unified Core Library (`src/ctrc/`)

| Path | Manuscript Mapping | Responsibility |
| :--- | :--- | :--- |
| `src/ctrc/__init__.py` | — | Public API exports (`CTRCModel`, `TDRRegressor`, `LSTMRegressor`, `TCNLSTMRegressor`, etc.). |
| `src/ctrc/tdr.py` | Sec. 2.2, Eqs. (1)–(7) | Multichannel Mackey–Glass Time-Delayed Reservoir (`TimeDelayedReservoir`) with Numba `@njit` acceleration and pure-NumPy fallback; mask generator (`generate_channel_masks`). |
| `src/ctrc/conceptor.py` | Sec. 2.3, Eqs. (12)–(16), (20)–(23); Sec. 4.2 | Analytical Conceptor computation (`compute_conceptor`), spectral effective dimensionality (`conceptor_spectral_stats`), Frobenius cosine overlap (`frobenius_cosine`), pooled Conceptor, normalized projection residuals (`projection_residuals`), EMA softmax gate (`residual_softmax_gate`), and state blending (`blend_projected_states`). |
| `src/ctrc/transfer.py` | Sec. 2.4, Eqs. (26)–(30); Sec. 4.2 | Closed-form source-prior ridge adaptation with unregularized bias (`prior_ridge_update`) and rank-one online Recursive Least Squares (`rls_rank_one_update`). |
| `src/ctrc/models.py` | Sec. 2.2–2.4 | High-level `TDRRegressor` and unified `CTRCModel` supporting `fit_multi_mode`, `adapt_mode`, `predict_mode`, and continuous `predict_transition`. |
| `src/ctrc/baselines.py` | Sec. 3.1 | PyTorch baselines matching exact R4 parameter counts: `TemporalConvNet` (`Chomp1d`, `TemporalBlock`), `BatchFirstLSTMNet` / `LSTMRegressor` (204,929 params for 12-ch), and `TCNLSTMNet` / `TCNLSTMRegressor` (1,005,377 params for 12-ch). |
| `src/ctrc/metrics.py` | Sec. 3.1, Eqs. (32)–(33); Sec. 3.4–3.5 | `compute_metrics` (RMSE, $R^2$ after warm-up), `compute_nrmse_pct` (ROM-normalized NRMSE%), and `compute_continuity_metrics` (boundary jump, $\pm 20$-sample RMS jerk, local smoothness). |
| `src/ctrc/utils.py` | — | Deterministic seeding (`set_global_seed`), variable-length sequence padding (`pad_and_stack`), CPU latency benchmarking (`benchmark_latency_ms`), and JSON I/O helpers. |

### C. Experimental Suites (`experiments/`)

#### 1. Gait120 Five-Scenario Benchmark (`experiments/gait120/`)
| Path | Manuscript Mapping | Responsibility |
| :--- | :--- | :--- |
| `experiments/gait120/config.py` | Sec. 2.1, 3.1, 4.1 | Strict 3-way cohort split (`S001–S013` train, `S018–S020` val, `S014–S017` test) and R4 verified hyperparameters (`N=90`, $\alpha=68.22$, $\mu=0.129$). |
| `experiments/gait120/data.py` | Sec. 2.1 | Loads 12-channel MVC-normalized sEMG (`ProcessedData_converted.mat`, 2000→100 Hz) and OpenSim knee angles (`.mot`), computes source-only min–max bounds, and performs chronological 30%/70% calibration/test splits. |
| `experiments/gait120/run_strict_ctrc.py` | Sec. 3.2, Figs. 2–3 | Trains & evaluates CT-RC (`7.82°`, $R^2=0.839$) and zero-shot TDR (`12.41°`) under the strict 3-way split. |
| `experiments/gait120/run_hpo.py` | Sec. 4.1, Fig. 7a–b | Runs virtual node sweep $N \in \{50,90,130,170,210\}$ and strict $10\times 10$ $(\alpha,\mu)$ grid search exclusively on `S018–S020`. |
| `experiments/gait120/run_baselines.py` | Sec. 3.1–3.2, Figs. 2–3 | Trains & fine-tunes `LSTM`, `LSTM-FT`, `TCN-LSTM`, and `TCN-LSTM-FT` baselines across all 5 modes. |
| `experiments/gait120/run_efficiency.py` | Sec. 3.3, Table 2, Fig. 4 | Benchmarks parameter counts, CPU fine-tuning time, and single-trial inference latency. |
| `experiments/gait120/analyze_conceptor.py` | Sec. 4.2 | Computes per-mode & pooled Conceptor effective dimensionality (`42.5 ± 3.5`, `46.3`), pairwise Frobenius cosine (`0.961 ± 0.012`), and readout transfer $L_2$ shift (`0.98% ± 0.39%`). |
| `experiments/gait120/analyze_emg_consistency.py` | Sec. 4.2 | Quantifies 12-channel sEMG pairwise consistency across all 5 gait modes (`0.63, 0.62, 0.37, 0.56, 0.38`). |

#### 2. Camargo Continuous Terrain Transitions (`experiments/camargo/`)
| Path | Manuscript Mapping | Responsibility |
| :--- | :--- | :--- |
| `experiments/camargo/matlab/export_camargo_subjects.m` | Sec. 3.4 | Exports raw Camargo et al. (2021) `.mat` tables (`AB06–AB09`) to structured CSV caches. |
| `experiments/camargo/data.py` | Sec. 3.4 | Paper-style 20–400 Hz Butterworth + Hampel + 250 ms RMS envelope sEMG preprocessing, `walk-rampdescent -> rampdescent` bout extraction, and source-only (`AB07–AB09`) normalization (`89.23°` span). |
| `experiments/camargo/run_transition.py` | Sec. 3.4, Fig. 5 | Executes R4 100 Hz zero-retuning CT-RC & adapted TDR evaluation, 200 Hz linear interpolation, and continuity metric calculation (`0.46°` boundary jump, `0.09e7 °/s³` RMS jerk). |

#### 3. Clinical Amputee Cross-Population Validation (`experiments/amputee/`)
| Path | Manuscript Mapping | Responsibility |
| :--- | :--- | :--- |
| `experiments/amputee/data.py` | Sec. 3.5 | Leakage-free 4-channel residual-limb (`RF, VL, VM, BF`) cycle loader for `HS1–HS6` and `AS1–AS3` (Fudan Ethics `FE23262I`). |
| `experiments/amputee/run_amputee.py` | Sec. 3.5, Table 3, Fig. 6 | Evaluates `N=270` (1,081 params) CT-RC (`HS→AS`, `Within-AS`, `AS→AS LOAO`), zero-shot baselines, `LSTM-FT`, and `TCN-LSTM-FT` under calibration-only 99th-percentile sEMG scaling. |

### D. Reproducible Figures, Verification, Artifacts & Tests

| Path | Responsibility |
| :--- | :--- |
| `scripts/reproduce_all_figures.py` | Single master entry point: verifies all 32 R4 metrics and regenerates Figs. 1–7 into `outputs/figures/`. |
| `scripts/verify_paper_numbers.py` | Automated numerical audit comparing every R4 headline metric against `artifacts/`. |
| `scripts/plot_fig1_framework.py` | Renders Fig. 1 CT-RC framework schematic (450 DPI PNG, PDF, SVG). |
| `scripts/plot_gait120_figures.py` | Renders Figs. 2, 3, 4, and 7 (`fig7_hpo`) from `artifacts/gait120/`. |
| `scripts/plot_fig5_camargo.py` | Renders Fig. 5 continuous transition plot from `artifacts/camargo/predictions_r3.npz`. |
| `scripts/plot_fig6_amputee.py` | Renders Fig. 6 (`fig6_amputee`) from `artifacts/amputee/`. |
| `artifacts/gait120/` | Curated strict CT-RC, baseline panels, Task 1 & strict HPO, Task 7 efficiency, and Conceptor stats JSONs. |
| `artifacts/camargo/` | Verified R4 Camargo predictions (`predictions_r3.npz`) and continuity metrics JSON. |
| `artifacts/amputee/` | Aggregated Table 3 JSON/CSV and de-identified representative `AS1` knee-angle trajectories (`preds_plot.npz`). |
| `artifacts/fig1_assets/` | Reference anatomical silhouette / waveform collage asset for Fig. 1 rendering. |
| `docs/assets/fig1_framework.png` | Rendered Fig. 1 banner embedded in `README.md` and `README_zh.md`. |
| `extras/` | Non-R4 supplementary scripts (`chinese_figures/` and `joint_lstm/` diagnostic experiment). |
| `tests/test_ctrc_core.py` | Unit tests verifying TDR shapes/determinism, Conceptor spectral bounds, closed-form prior ridge vs. exact objective, RLS updates, residual gate monotonicity, and PyTorch baseline parameter counts. |
| `tests/test_artifacts_and_metrics.py` | Contract tests ensuring every curated artifact exists and passes all 32 R4 numerical parity checks. |
