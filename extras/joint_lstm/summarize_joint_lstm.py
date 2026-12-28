"""Verify paired test predictions and archive a completed joint-LSTM run."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import compute_metrics
from .run_joint_lstm import write_json


def summarize(run_dir: Path, reference_dir: Path, strict_dir: Path, archive_dir: Path | None) -> None:
    """Recompute new metrics and require identical targets for historical pairs."""
    completion = json.loads((run_dir / "completion.json").read_text(encoding="utf-8"))
    if completion != {"status": "completed", "mode": "train", "cases": 20}:
        raise ValueError(f"Expected a completed 20-case training run: {completion}")
    current = pd.read_csv(run_dir / "metrics.csv")
    if len(current) != 40 or current.duplicated(["scene", "subject", "model"]).any():
        raise ValueError("Expected exactly 40 unique joint/finetuned metric rows")
    old_predictions = json.loads((reference_dir / "task3_to_5_family_predictions.json").read_text(encoding="utf-8"))["predictions"]
    strict_predictions = json.loads((strict_dir / "strict_ctrc_trc_predictions.json").read_text(encoding="utf-8"))
    if isinstance(strict_predictions, dict):
        strict_predictions = strict_predictions["predictions"]
    old = pd.read_csv(reference_dir / "task3_to_5_family_rows.csv")
    strict = pd.read_csv(strict_dir / "strict_ctrc_trc_rows.csv")
    checked: list[dict] = []
    for (scene, subject), case in current.groupby(["scene", "subject"]):
        directory = run_dir / f"{scene}_{subject}"
        arrays = np.load(directory / "predictions.npz")
        truth = arrays["y_true"].reshape(-1)
        for name, key in [("Joint-LSTM", "y_joint"), ("Joint-LSTM-FT", "y_joint_ft")]:
            recalculated = compute_metrics(truth, arrays[key], skip_initial=50)
            stored = case[case.model == name].iloc[0]
            for metric in ["R2", "RMSE", "n_eval"]:
                if not np.isclose(recalculated[metric], stored[metric], rtol=1e-6, atol=1e-6):
                    raise ValueError(f"{scene}/{subject}/{name}: stored {metric} disagrees with predictions")
        for source_name, predictions, models in [
            ("historical", old_predictions, ["T-C-RC", "LSTM", "LSTM-FT"]),
            ("strict", strict_predictions, ["T-C-RC"]),
        ]:
            for model in models:
                records = [r for r in predictions if r["scene"] == scene and r["subject"] == subject and r["model"] == model]
                if len(records) != 1:
                    raise ValueError(f"{source_name}/{scene}/{subject}/{model}: expected one prediction record")
                historical_truth = np.asarray(records[0]["y_true"]).reshape(-1)
                if historical_truth.shape != truth.shape or not np.allclose(truth, historical_truth, rtol=0, atol=1e-5):
                    raise ValueError(f"{source_name}/{scene}/{subject}/{model}: different test truth")
                if int(records[0]["n_eval"]) != int(case.iloc[0].n_eval):
                    raise ValueError(f"{source_name}/{scene}/{subject}/{model}: different evaluation length")
                reference_rows = strict if source_name == "strict" else old
                reference_row = reference_rows[(reference_rows.scene == scene) & (reference_rows.subject == subject) & (reference_rows.model == model)]
                if len(reference_row) != 1:
                    raise ValueError(f"{source_name}/{scene}/{subject}/{model}: ambiguous reference metric row")
                reference_metrics = compute_metrics(historical_truth, records[0]["y_pred"], 50)
                for metric in ["R2", "RMSE", "n_eval"]:
                    if not np.isclose(reference_metrics[metric], reference_row.iloc[0][metric], rtol=1e-6, atol=1e-6):
                        raise ValueError(f"{source_name}/{scene}/{subject}/{model}: reference {metric} disagrees with predictions")
                checked.append({"source": source_name, "scene": scene, "subject": subject, "model": model,
                                "max_abs_target_difference": float(np.max(np.abs(truth - historical_truth)))})
        for file in ["best.pt", "last.pt", "curve.json", "training.json"]:
            if not (directory / file).is_file():
                raise FileNotFoundError(directory / file)
    historical = old[old.model.isin(["T-C-RC", "LSTM", "LSTM-FT"])][["scene", "subject", "model", "R2", "RMSE", "n_eval"]].copy()
    historical["model"] = historical.model.replace({"T-C-RC": "CT-RC (historical)", "LSTM": "Scene-LSTM", "LSTM-FT": "Scene-LSTM-FT"})
    strict_rows = strict[strict.model == "T-C-RC"][["scene", "subject", "model", "R2", "RMSE", "n_eval"]].copy()
    strict_rows["model"] = "CT-RC (validation-tuned)"
    combined = pd.concat([historical, strict_rows, current], ignore_index=True)
    if not combined.groupby(["scene", "model"]).size().eq(4).all():
        raise ValueError("Each scene/model must have exactly four target subjects")
    scenes = combined.groupby(["scene", "model"], sort=False)[["R2", "RMSE"]].mean().reset_index()
    macro = scenes.groupby("model", sort=False)[["R2", "RMSE"]].mean().reset_index()
    combined.to_csv(run_dir / "comparison_subjects.csv", index=False)
    scenes.to_csv(run_dir / "comparison_scenes.csv", index=False)
    macro.to_csv(run_dir / "comparison_macro.csv", index=False)
    paired = combined.pivot(index=["scene", "subject"], columns="model", values="R2")
    effects = {
        "joint_ft_minus_scene_ft_macro_r2": float((paired["Joint-LSTM-FT"] - paired["Scene-LSTM-FT"]).mean()),
        "joint_ft_beats_scene_ft_cases": int((paired["Joint-LSTM-FT"] > paired["Scene-LSTM-FT"]).sum()),
        "joint_ft_minus_joint_base_macro_r2": float((paired["Joint-LSTM-FT"] - paired["Joint-LSTM"]).mean()),
        "joint_ft_beats_joint_base_cases": int((paired["Joint-LSTM-FT"] > paired["Joint-LSTM"]).sum()),
        "joint_ft_minus_ctrc_tuned_macro_r2": float((paired["Joint-LSTM-FT"] - paired["CT-RC (validation-tuned)"]).mean()),
        "joint_ft_beats_ctrc_tuned_cases": int((paired["Joint-LSTM-FT"] > paired["CT-RC (validation-tuned)"]).sum()),
    }
    write_json(run_dir / "paired_effects.json", effects)
    write_json(run_dir / "comparison_audit.json", {"verified_prediction_pairs": len(checked), "pairs": checked,
        "reference_dir": str(reference_dir), "strict_dir": str(strict_dir),
        "aggregation": "equal-weight subject means within scene, then equal-weight mean across five scenes"})
    table = ["| 模型 | Macro R² ↑ | Macro RMSE（°）↓ |", "|---|---:|---:|"]
    for row in macro.itertuples():
        table.append(f"| {row.model} | {row.R2:.4f} | {row.RMSE:.3f} |")
    curve_info = []
    for path in sorted(run_dir.glob("*/training.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        curve_info.append({"stage": path.parent.name, **info})
    write_json(run_dir / "training_summary.json", curve_info)
    near_limit = [r["stage"] for r in curve_info if r["best_epoch"] >= int(r["params"]["epochs"]) - 10]
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    note = "\n".join([
        "---", "date: 2026-10-25", "experiment_id: GAIT-B-261025-001", "status: completed",
        "classification: single-seed exploratory", "tags: [Gait120, LSTM, joint-pretraining]", "---", "",
        "# Gait120 五场景联合 LSTM 预训练与独立微调", "",
        "## 目的与变化", "",
        "检验跨场景联合预训练对 LSTM 的影响。源被试、预处理、目标划分和评价口径沿用历史流程；"
        "由每场景预训练改为共用一个五场景 checkpoint，每个目标被试×场景从该 checkpoint 独立微调。",
        "源样本按周期直接混合，不额外均衡场景权重。历史 Scene-LSTM 与 Scene-LSTM-FT 的预训练并非同一个 checkpoint；"
        "新 Joint-LSTM 与 Joint-LSTM-FT 则严格共享预训练权重，因此历史微调收益与本轮微调收益不构成严格配对消融。", "",
        "## 数据与训练", "",
        r"数据根目录：D:\FDUROP\2025Gait120。MAT：EMG/ProcessedData_converted.mat；"
        "五场景 LevelWalking/SlopeAscent/SlopeDescent/StairAscent/StairDescent。",
        "源训练 S001–S013：641 周期；验证 S018–S020：147 周期；目标 S014–S017。"
        "MAT 原始12通道顺序，通道解剖标签未核实；目标 MOT knee_angle_r（°）。",
        "EMGs_norm 包络 → [::20]（2000→100 Hz；用户确认沿用已有包络）→ 与原生膝角按最短长度截齐"
        " → 训练源数据全局 minmax 归一化目标 → 整周期输入。上游包络滤波参数和输入归一化拟合范围未核实。",
        "目标 min=-103.15892028808594°，max=-1.3047306537628174°；验证、微调和测试复用。"
        "不新增目标平滑、插值、lag、滑窗或增强。输入 [B,T,12]、目标 [B,T,1]；零 padding 参与训练 MSE。",
        "LSTM 2层×128 hidden；Adam lr=0.001，batch=16，seed=42；预训练和每次微调上限均为400 epoch，patience=40。"
        "预训练由独立源验证被试选 epoch；微调沿用训练数据自身选择 epoch。",
        "目标周期按 Trial/Step 字符串排序，前约30%微调，其余测试；通常3/7周期。"
        "S016平地2/6、S017平地3/6。18/20组合共享Trial的不同Step，故不能解释为独立bout泛化。",
        "测试预测反归一化后沿用旧评价：先拼接所有测试周期，再跳过开头50点。"
        "逐被试计算R²、RMSE，先场景内等权平均，再五场景等权汇总。", "",
        "## 结果", "", *table, "",
        f"已复核 {len(checked)} 组历史预测与本轮真值逐点一致（容差1e-5），且评价点数相同；"
        "新结果从保存的预测重新计算后与CSV一致。CT-RC两行来自不同既有参数版本，不能混称为同一次模型结果。", "",
        f"预训练最佳 epoch：{next(r['best_epoch'] for r in curve_info if r['stage'] == 'pretrain')}；"
        f"最佳epoch距预算上限≤10的阶段：{', '.join(near_limit) or '无'}。", "",
        "## 结论边界与后续决策", "",
        f"联合微调相对历史单场景微调的Macro R²差值：{effects['joint_ft_minus_scene_ft_macro_r2']:+.4f}；"
        f"20个组合中{effects['joint_ft_beats_scene_ft_cases']}个更高。"
        f"联合微调相对本轮未微调共同模型的Macro R²差值：{effects['joint_ft_minus_joint_base_macro_r2']:+.4f}；"
        f"20个组合中{effects['joint_ft_beats_joint_base_cases']}个更高。"
        f"联合微调相对验证调参CT-RC的Macro R²差值：{effects['joint_ft_minus_ctrc_tuned_macro_r2']:+.4f}。", "",
        "本轮为单seed探索性结果，仅支持当前4个目标被试、5场景和既有周期划分下的描述性比较。"
        "不据此声称统计显著或独立bout泛化；共享Trial、padding损失和微调训练集选epoch的限制均保留。"
        "本批次未计算jerk、相位时滞或独立bout结果，不对平滑性和时序精度作结论。后续正式重复实验需另行审计确认。", "",
        "另一个可比性边界：联合训练按全部源周期最长长度补零，单场景训练按该场景最长长度补零。"
        "因为旧协议未mask padding，预训练范围变化也改变了padding损失占比，不能视为完全排除该因素的消融。", "",
        "## 版本、检查与产物", "",
        f"Git commit：{provenance['commit']}；dirty：{provenance['dirty']}。运行时Git状态及差异已保存。",
        f"环境：D:/SoftWare/anaconda3/python.exe；PyTorch {provenance['torch']}；NumPy {provenance['numpy']}；{provenance['device']}。",
        "已执行：语法检查、回调开启前后训练权重一致性检查、2epoch小样本冒烟、完整已确认批次，"
        "以及结果真值对齐/指标重算/权重文件完整性检查。完整pytest未运行：本次以定向训练和产物核验覆盖改动。",
        f"本轮原始产物：{run_dir}；预训练 pretrain/best.pt、last.pt；各目标目录保存同名权重及curve.json、predictions.npz。",
        f"历史场景模型：{reference_dir}；验证调参CT-RC：{strict_dir}。", "",
        "## 最简复现命令", "",
        "从 D:/Projects/Gait120 执行。使用上述commit加本轮tracked_changes.patch及runner_source.py恢复实现；"
        "当前环境使用base Python。下列命令输出新目录，若该目录已存在会拒绝运行，不覆盖本轮产物。"
        "命令生成主要训练和评价指标；历史对照由 summarize_joint_lstm.py 从既有预测重算汇总。", "",
        "```powershell", "python -m pipeline_final.tasks.run_joint_lstm --mode train --output results_final/joint_lstm_20261025_seed42_reproduce", "```", "",
    ])
    (run_dir / "实验日志.md").write_text(note, encoding="utf-8")
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=False)
        data_dir = archive_dir / "数据"
        data_dir.mkdir()
        for filename in ["metrics.csv", "summary.json", "comparison_subjects.csv", "comparison_scenes.csv", "comparison_macro.csv",
                         "comparison_audit.json", "paired_effects.json", "training_summary.json", "data_audit.json", "resolved_config.json",
                         "provenance.json", "tracked_changes.patch", "runner_source.py", "completion.json"]:
            shutil.copy2(run_dir / filename, data_dir / filename)
        shutil.copy2(Path(__file__), data_dir / "summarize_joint_lstm.py")
        for path in run_dir.glob("*/curve.json"):
            shutil.copy2(path, data_dir / f"{path.parent.name}_curve.json")
        shutil.copy2(run_dir / "实验日志.md", archive_dir / "实验日志.md")
    print("\n".join(table))
    print(f"Verified {len(checked)} historical pairs; archived to {archive_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=Path("results_final/task3_to_6_aligned_full_with_rcfamily_n90"))
    parser.add_argument("--strict-dir", type=Path, default=Path("results_final/strict_ctrc_trc_final_ap68p219_mu0p129155"))
    parser.add_argument("--archive-dir", type=Path)
    args = parser.parse_args()
    summarize(args.run_dir.resolve(), args.reference_dir.resolve(), args.strict_dir.resolve(),
              args.archive_dir.resolve() if args.archive_dir else None)
