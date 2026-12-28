"""Contract tests verifying all curated R4 artifacts and manuscript numbers."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_paper_numbers import verify_all


def test_required_artifacts_present() -> None:
    required = [
        "artifacts/gait120/strict_final_summary.json",
        "artifacts/gait120/strict_ctrc_trc_predictions.json",
        "artifacts/gait120/task1_rc_search_summary.json",
        "artifacts/gait120/strict_hpo_summary.json",
        "artifacts/gait120/task7_accelerated_rc_summary.json",
        "artifacts/gait120/gait120_conceptor_readout_stats.json",
        "artifacts/camargo/predictions_r3.npz",
        "artifacts/camargo/fig5_metrics_verified_r3.json",
        "artifacts/amputee/amputee_v2_summary.json",
        "artifacts/amputee/amputee_v2_per_subject.csv",
        "artifacts/amputee/preds_plot.npz",
        "artifacts/fig1_assets/fig1_source_collage.png",
        "docs/assets/fig1_framework.png",
    ]
    for rel in required:
        assert (REPO_ROOT / rel).is_file(), f"Missing required artifact: {rel}"


def test_all_r4_manuscript_numbers_pass() -> None:
    result = verify_all()
    assert result["passed"] >= 28
