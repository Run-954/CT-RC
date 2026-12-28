"""Verify every headline numerical result in the R4 manuscript against artifacts/."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
SCENES = ["LevelWalking", "SlopeAscent", "SlopeDescent", "StairAscent", "StairDescent"]


def _load(rel: str) -> dict:
    return json.loads((ARTIFACTS / rel).read_text(encoding="utf-8"))


def verify_all() -> dict:
    checks = []

    def check(name: str, actual: float, expected: float, tol: float = 0.02) -> None:
        ok = abs(actual - expected) <= tol
        checks.append((name, actual, expected, tol, ok))
        if not ok:
            raise AssertionError(f"Mismatch for {name}: actual={actual:.4f}, expected={expected:.4f} (tol={tol})")

    # 1. Gait120 strict 3-way CT-RC (Sec. 3.2, Fig. 2)
    g120 = _load("gait120/strict_final_summary.json")
    ct_rmses = [g120["rmse"]["T-C-RC"][s] for s in SCENES]
    ct_r2s = [g120["r2"]["T-C-RC"][s] for s in SCENES]
    check("Gait120 CT-RC Macro RMSE (deg)", float(np.mean(ct_rmses)), 7.82, 0.02)
    check("Gait120 CT-RC Macro R^2", float(np.mean(ct_r2s)), 0.839, 0.002)
    check("Gait120 CT-RC LevelWalking RMSE", g120["rmse"]["T-C-RC"]["LevelWalking"], 5.82, 0.02)
    check("Gait120 CT-RC SlopeAscent RMSE", g120["rmse"]["T-C-RC"]["SlopeAscent"], 6.93, 0.02)
    check("Gait120 CT-RC SlopeDescent RMSE", g120["rmse"]["T-C-RC"]["SlopeDescent"], 8.87, 0.02)
    check("Gait120 CT-RC StairAscent RMSE", g120["rmse"]["T-C-RC"]["StairAscent"], 7.15, 0.02)
    check("Gait120 CT-RC StairDescent RMSE", g120["rmse"]["T-C-RC"]["StairDescent"], 10.31, 0.02)

    # 2. Gait120 Table 2 Efficiency
    t7 = {r["model"]: r for r in _load("gait120/task7_accelerated_rc_summary.json")["rows"]}
    check("Table 2 CT-RC params", float(t7["TC-RC"]["trainable_params"]), 1081.0, 0.5)
    check("Table 2 CT-RC FT time (s)", float(t7["TC-RC"]["finetune_time_mean_sec"]), 0.03, 0.01)
    check("Table 2 CT-RC infer (ms)", float(t7["TC-RC"]["infer_time_mean_sec"]) * 1000.0, 2.69, 0.02)
    check("Table 2 LSTM-FT params", float(t7["LSTM-FT"]["trainable_params"]), 204929.0, 0.5)
    check("Table 2 TCN-LSTM-FT params", float(t7["TCN-LSTM-FT"]["trainable_params"]), 1005377.0, 0.5)

    # 3. Gait120 Strict HPO (Sec. 4.1, Fig. 7b)
    hpo = _load("gait120/strict_hpo_summary.json")["best"]
    check("Sec. 4.1 Best aperture", float(hpo["aperture"]), 68.22, 0.02)
    check("Sec. 4.1 Best mu", float(hpo["mu"]), 0.129, 0.002)
    check("Sec. 4.1 Best Val R^2", float(hpo["R2"]), 0.8125, 0.001)

    # 4. Section 4.2 Conceptor spectral & readout analysis
    cs = _load("gait120/gait120_conceptor_readout_stats.json")
    check("Sec. 4.2 Conceptor mean d_eff", float(cs["d_eff_mean"]), 42.5, 0.1)
    check("Sec. 4.2 Pooled d_eff", float(cs["d_eff_pooled"]), 46.3, 0.1)
    check("Sec. 4.2 Pairwise cosine mean", float(cs["pairwise_frob_cos_offdiag"]["mean"]), 0.961, 0.002)
    check("Sec. 4.2 Readout rel L2 shift (%)", float(cs["readout_transfer_summary"]["rel_l2_w_mean"]) * 100.0, 0.98, 0.02)

    # 5. Camargo Continuous Transitions (Sec. 3.4, Fig. 5)
    cam = _load("camargo/fig5_metrics_verified_r3.json")
    check("Camargo CT-RC Overall RMSE (deg)", float(cam["models"]["CT-RC"]["overall_RMSE_deg"]), 7.02, 0.02)
    check("Camargo CT-RC Overall R^2", float(cam["models"]["CT-RC"]["overall_R2"]), 0.889, 0.002)
    check("Camargo CT-RC Boundary jump (deg)", float(cam["models"]["CT-RC"]["boundary_jump_deg"]), 0.46, 0.02)
    check("Camargo TDR Boundary jump (deg)", float(cam["models"]["TDR"]["boundary_jump_deg"]), 7.33, 0.02)
    check("Camargo LSTM-FT Boundary jump (deg)", float(cam["models"]["LSTM-FT"]["boundary_jump_deg"]), 12.83, 0.02)

    # 6. Clinical Amputee Validation (Sec. 3.5, Table 3, Fig. 6)
    amp = _load("amputee/amputee_v2_summary.json")
    check("Amputee CT-RC (HS->AS) Macro RMSE", float(amp["models"]["CT-RC"]["macro"]["rmse_deg"]), 7.71, 0.02)
    check("Amputee CT-RC LevelWalking RMSE", float(amp["models"]["CT-RC"]["per_scenario"]["S4x0"]["rmse_deg"]["mean"]), 5.88, 0.02)
    check("Amputee CT-RC 4-Mode R^2", float(amp["models"]["CT-RC"]["macro"]["r2_ex_u4"]), 0.662, 0.002)
    check("Amputee Within-AS Macro RMSE", float(amp["models"]["CT-RC (Within-AS)"]["macro"]["rmse_deg"]), 8.15, 0.02)
    check("Amputee AS->AS LOAO Macro RMSE", float(amp["models"]["CT-RC (AS-prior)"]["macro"]["rmse_deg"]), 8.20, 0.02)
    check("Amputee LSTM-FT Macro RMSE", float(amp["models"]["LSTM-FT"]["macro"]["rmse_deg"]), 9.15, 0.02)
    check("Amputee TCN-LSTM-FT Macro RMSE", float(amp["models"]["TCN-LSTM-FT"]["macro"]["rmse_deg"]), 6.65, 0.02)
    check("Amputee CT-RC FT time (s)", float(amp["efficiency"]["CT-RC"]["ft_time_s"]), 0.055, 0.003)

    return {"passed": len(checks), "checks": checks}


def main() -> None:
    res = verify_all()
    print(f"Verified {res['passed']}/{res['passed']} R4 manuscript metrics against curated artifacts:")
    for name, actual, expected, tol, _ in res["checks"]:
        print(f"  [PASS] {name:38s} | actual={actual:10.4f} | paper={expected:10.4f}")


if __name__ == "__main__":
    main()
