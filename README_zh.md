<div align="center">

# CT-RC：面向肌电步态动力学建模的概念器增强迁移储备池计算

**拟发表论文官方开源代码（Revision 4 终稿对齐版）**  
*Learning Human Gait Dynamics from sEMG: A Time-delayed Reservoir Computing Method*  
周润<sup>1</sup>，张小旭<sup>1,2*</sup>，吕扬<sup>3</sup>，张健<sup>3</sup>，宋扬<sup>3</sup>，徐鉴<sup>1</sup>  
（<sup>1</sup>复旦大学智能机器人与先进制造创新学院；<sup>2</sup>复旦大学脑科学前沿科学中心；<sup>3</sup>蚂蚁集团）

[English README](README.md) · [项目架构清单](ARCHITECTURE.md) · [完整复现指南](REPRODUCE.md)

</div>

---

<p align="center">
  <img src="docs/assets/fig1_framework.png" alt="CT-RC 架构示意图 (Fig. 1)" width="88%">
</p>

## 核心亮点

- **轻量化延迟储备池（Sec. 2.2）**：采用单非线性节点 Mackey–Glass 延迟微分方程构造 1,080 维时序动态状态，仅需 **1,081 个可训练读出参数**（较 LSTM 减少 99.5%，较 TCN–LSTM 减少 99.9%）。
- **单储备池多场景共享与残差软切换（Sec. 2.3 & 3.4）**：为 5 类步态构造 Conceptor 投影矩阵，共享同一线性读出层；在 Camargo 连续平地→下坡切换中将边界跳变降低 **93.7%–96.4%**（降至 **0.46°**），过渡窗 RMS jerk 降低 **96.5%–98.8%**。
- **毫秒级闭式跨被试迁移（Sec. 2.4 & 3.3）**：基于源先验闭式岭回归，在 CPU 上仅需 **0.03 s** 即可完成目标被试个性化适配（较深度网络微调提速 **>600×**），单试次推理耗时 **2.69 ms**。
- **健康人→截肢者跨人群验证（Sec. 3.5）**：在复旦伦理批准（`FE23262I`）的大腿截肢临床数据上，仅用 4 通道残肢肌电（`RF, VL, VM, BF`，`N = 270`，零超参重调）实现 **7.71°** 五场景宏平均 RMSE（平地 **5.88° / 9.3% NRMSE**），适配耗时仅 **0.055 s**，精度优于微调 LSTM（9.15°）。

## 快速上手（无需下载原始数据即可一键复现全部 Figs. 1–7）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# 一键复核论文 R4 全部 32 项核心指标 + 重绘 Figs. 1–7（450 DPI PNG & 矢量 PDF）
python scripts/reproduce_all_figures.py

# 运行核心算法与产物一致性单元测试
pytest -v
```

生成的全部高分辨率图件将输出至 `outputs/figures/`。如需基于本地原始数据集（Gait120 / Camargo / 临床截肢数据）从头训练并完整复现实验，请参阅 [REPRODUCE.md](REPRODUCE.md)；如需查看仓库逐目录/逐文件架构清单，请参阅 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 数据获取与伦理说明

- **Gait120** 与 **Camargo** 均为公开步态数据集，运行端到端脚本时通过 `--data-root` / `--cache-dir` 或环境变量指定本地路径即可。
- **临床截肢者数据（伦理号 `FE23262I`）**不包含任何原始临床肌电记录，仅在 `artifacts/amputee/` 中保留用于复现 Table 3 与 Fig. 6 的汇总指标及脱敏代表性膝角预测曲线。如需完整临床数据，请按论文 Data Availability 声明联系通讯作者（`zhangxiaoxu@fudan.edu.cn`）。
- 未写入 R4 英文终稿的中文配图脚本及五场景联合预训练 LSTM 补充核对实验归档于 `extras/` 目录，与主论文代码完全解耦。
