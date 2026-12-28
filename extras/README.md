# Supplementary & Non-R4 Extras

This directory archives supplementary scripts and diagnostic experiments that are **not part of the final English JBE Revision 4 manuscript**, kept cleanly separated from the main paper reproduction codebase:

- `chinese_figures/`
  - `plot_gait120_chinese.py`: Chinese-language figure generator for Gait120 thesis/presentation slides.
  - `plot_camargo_transition_zh.py`: Chinese-language scatter/transition figure script for Camargo continuous walking.
- `joint_lstm/`
  - `run_joint_lstm.py`, `summarize_joint_lstm.py`, `plot_joint_lstm_stair_ascent.py`, and `results/`: Supplementary diagnostic experiment comparing a single five-scenario jointly pretrained LSTM (`Joint-LSTM` / `Joint-LSTM-FT`) against scenario-specific LSTMs on Gait120 (0-shot macro RMSE 14.92°, fine-tuned macro RMSE 6.79°).
