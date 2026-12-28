# Reproduction Guide (`CT-RC`)

This guide covers both **Fast Mode** (regenerating all R4 figures and verifying every published metric in ~15 seconds without downloading raw datasets) and **Full End-to-End Mode** (re-running experiments directly from raw sEMG/kinematic datasets).

---

## 1. Environment Setup

Tested on Python 3.10–3.12 (Windows / Linux / macOS):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Run the automated test suite to verify the installation:

```bash
pytest -v
```

---

## 2. Fast Mode: Reproduce All R4 Figures (Figs. 1–7) & Verify Tables

```bash
python scripts/reproduce_all_figures.py
```

Outputs are written to `outputs/figures/`:
- `fig1.png` / `fig1.pdf` / `fig1.svg` — CT-RC framework schematic (Section 2, Fig. 1)
- `fig2.png` / `fig2.pdf` — Gait120 five-scenario RMSE comparison (Section 3.2, Fig. 2)
- `fig3.png` / `fig3.pdf` — Representative unseen subject `S014` trajectories (Section 3.2, Fig. 3)
- `fig4.png` / `fig4.pdf` — Parameter & fine-tuning efficiency comparison (Section 3.3, Fig. 4)
- `fig5.png` / `fig5.pdf` — Camargo continuous walk-to-descent transition (Section 3.4, Fig. 5)
- `fig6_amputee.png` / `fig6_amputee.pdf` — Transfemoral amputee cross-population validation (Section 3.5, Fig. 6)
- `fig7_hpo.png` / `fig7_hpo.pdf` — Virtual node sweep & strict validation HPO heatmap (Section 4.1, Fig. 7)

To run only the numerical audit against R4 tables:

```bash
python scripts/verify_paper_numbers.py
```

---

## 3. Full End-to-End Mode (From Raw Datasets)

### A. Gait120 Five-Scenario Benchmark (Sections 3.2–3.3, 4.1–4.2)

Set `GAIT120_DATA_ROOT` to your local Gait120 directory (containing `Gait120_001_to_010/`, `Gait120_011_to_020/`):

```powershell
$env:GAIT120_DATA_ROOT = "D:\path\to\Gait120"

# 1. Strict three-way CT-RC & zero-shot TDR (Macro RMSE = 7.82 deg, R^2 = 0.839)
python -m experiments.gait120.run_strict_ctrc

# 2. Virtual node sweep (Fig. 7a) & strict 10x10 validation HPO (Fig. 7b)
python -m experiments.gait120.run_hpo --task all

# 3. Section 4.2 Conceptor spectral dimensionality & readout transfer L2 shift
python -m experiments.gait120.analyze_conceptor

# 4. Section 4.2 12-channel sEMG consistency across five scenarios
python -m experiments.gait120.analyze_emg_consistency

# 5. Table 2 CPU fine-tuning & inference latency benchmark
python -m experiments.gait120.run_efficiency

# 6. Deep learning baselines (LSTM, LSTM-FT, TCN-LSTM, TCN-LSTM-FT; GPU recommended)
python -m experiments.gait120.run_baselines
```

### B. Camargo Continuous Terrain Transitions (Section 3.4, Fig. 5)

1. Export `AB06–AB09` `.mat` archives to CSV using MATLAB:
   ```matlab
   addpath('experiments/camargo/matlab');
   export_camargo_subjects('/path/to/CamargoData', '/path/to/cache_multi', {'AB06','AB07','AB08','AB09'});
   ```
2. Run the 100 Hz zero-retuning CT-RC & adapted TDR evaluation:
   ```powershell
   $env:CAMARGO_CACHE_ROOT = "D:\path\to\cache_multi"
   python -m experiments.camargo.run_transition
   ```

### C. Clinical Amputee Cross-Population Validation (Section 3.5, Table 3, Fig. 6)

Requires authorized access to the clinical dataset (Ethics `FE23262I`, available upon request from the corresponding author):

```powershell
$env:AMPUTEE_DATA_ROOT = "D:\path\to\clinical_amputee\Data"

# Fast reservoir-only check (CT-RC HS->AS, Within-AS, AS->AS LOAO, zero-shot TDR)
python -m experiments.amputee.run_amputee --skip-deep

# Full benchmark including LSTM-FT and TCN-LSTM-FT
python -m experiments.amputee.run_amputee
```
