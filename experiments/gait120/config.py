"""Configuration for the Gait120 five-scenario benchmark (R4 strict three-way split)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

SCENES: List[str] = [
    "LevelWalking",
    "SlopeAscent",
    "SlopeDescent",
    "StairAscent",
    "StairDescent",
]

SCENE_LABELS: Dict[str, str] = {
    "LevelWalking": "Level walking",
    "SlopeAscent": "Slope ascent",
    "SlopeDescent": "Slope descent",
    "StairAscent": "Stair ascent",
    "StairDescent": "Stair descent",
}

TERRAIN_MODES: Dict[int, str] = {idx + 1: name for idx, name in enumerate(SCENES)}

# Validation-selected R4 hyperparameters (strict split: Train S001-S013, Val S018-S020)
R4_APERTURE: float = 68.2190320772197
R4_MU: float = 0.12915496650148828


def resolve_gait120_root(cli_path: str | Path | None = None) -> Path:
    """Resolve the local Gait120 dataset directory from CLI argument or GAIT120_DATA_ROOT."""
    raw = str(cli_path) if cli_path is not None else os.environ.get("GAIT120_DATA_ROOT", "")
    if not raw:
        raise ValueError(
            "Gait120 dataset root not specified. Pass --data-root or set GAIT120_DATA_ROOT."
        )
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Gait120 dataset directory does not exist: {path}")
    return path


@dataclass
class Gait120Config:
    """Strict leakage-free configuration matching R4 Sections 2.1, 3.1, and 4.1."""

    train_subjects: List[int] = field(default_factory=lambda: list(range(1, 14)))
    val_subjects: List[int] = field(default_factory=lambda: [18, 19, 20])
    test_subjects: List[int] = field(default_factory=lambda: [14, 15, 16, 17])

    skip_initial: int = 50
    random_seed: int = 42
    ft_ratio: float = 0.3

    rc_params: Dict[str, float | int] = field(
        default_factory=lambda: {
            "n_channels": 12,
            "n_nodes_per_channel": 90,
            "eta": 0.9,
            "gamma": 0.45,
            "alpha": 0.9,
            "theta": 0.8,
            "lambda_reg": 1e-2,
            "lambda_src": 1e-3,
        }
    )
    conceptor_aperture: float = R4_APERTURE
    transfer_mu: float = R4_MU

    lstm_params: Dict[str, float | int] = field(
        default_factory=lambda: {
            "input_size": 12,
            "hidden_size": 128,
            "num_layers": 2,
            "output_size": 1,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "epochs": 400,
            "patience": 40,
            "val_ratio": 0.2,
        }
    )
    tcn_lstm_params: Dict[str, float | int | List[int]] = field(
        default_factory=lambda: {
            "input_size": 12,
            "tcn_channels": [64, 64, 64, 64],
            "tcn_kernel_size": 5,
            "tcn_dropout": 0.2,
            "lstm_hidden_size": 256,
            "lstm_num_layers": 2,
            "lstm_dropout": 0.2,
            "output_size": 1,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "epochs": 300,
            "patience": 20,
            "val_ratio": 0.2,
        }
    )
