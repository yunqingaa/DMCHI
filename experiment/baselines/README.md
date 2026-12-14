
# DMCHI 的四种外部基线

在项目根目录运行（安装本项目的 NumPy、SciPy、scikit-learn、PyTorch、PM4Py、pandas、python-Levenshtein 依赖）：

```bash
python -u experiment/external_baselines.py --seeds 42 43 44 45 46
```

默认六数据集、K=5、四种方法，每种方法五个种子。原入口
`python experiment/baseline_experiment_replacement.py` 也转发至此入口。
可用 `--datasets Dataset1 Dataset5`、`--methods concat kmedoids dec entropic`
选择数据集和方法。Dataset1–6 依次是 BPI 2012、BPI 2013、BPI 2017、BPI 2019、Hospital Billing、Permit Log。

## 方法与训练设置

| 参数代码 | 实现与默认设置 |
| --- | --- |
| `concat` | 活动控制流、组织、四维性能特征分别 StandardScaler，再拼接；KMeans，n_init=10。没有学习式融合或 DMCHI 嵌入。 |
| `kmedoids` | 活动 Token 序列 Levenshtein 距离，频率加权 PAM，最多 100 次交换。仅合并完全相同序列并使用原始出现次数作为权重，目标函数仍覆盖所有原始轨迹；最终标签展开至每个原始 ID。距离使用磁盘 NPY 缓存，默认上限 2 GiB，超限明确记录。 |
| `mtc` | 原始资源、活动和直接跟随频数三视图，kNN k=3；原始稠密图嵌入与三视图 GCN、融合 GCN、双线性解码器；视图/融合层均为 [64,64]；图嵌入和编码器分别预训练 2000 轮，联合训练 400 轮，最终嵌入 KMeans。 |
| `dec` | 拼接标准化特征；编码器 [500,500,2000,10]、对称解码器，AE MSE 预训练 50 轮；KMeans 初始化中心，Student-t 分配与全体样本目标分布 KL 优化 100 轮，lr=0.001、batch=256；至少 10 轮后允许标签变化率小于 0.001 提前停止。优化阶段冻结解码器，没有 DMCHI 约束/重构损失；最终标签取 Student-t 分配最大值。 |

各方法的实际参数、包版本、种子、数据范围、标签 ID 哈希均写入配置。
DEC/MTC 每轮损失、PAM 每次交换目标写入 `history.jsonl`。

## 原始轨迹评价与数据范围

`population.py` 由 DMCHI 主实验和四种基线共同调用，使用相同有效轨迹筛选、时间排序、Token 特征及原始 ID。
四种基线直接产出原始轨迹标签；DMCHI 的最终簇标签通过统一评价器映射回原始轨迹。
全部调用 `trace_evaluation.evaluate_original_traces`，轮廓系数使用同一原始轨迹特征空间和固定抽样规则；流程发现统一 Inductive Miner、noise=0，以及相同 Fitness、Precision、Simplicity 接口。
MTC 的训练视图保留原定义，评价视图统一；其他辅助指标仅保存到文件。

终端显示 Silhouette、Fitness、Precision、Simplicity 和运行状态。五种子均值/样本标准差必须有完整的五个有效结果；缺失、退化或资源超限不计作零，也不会以剩余种子均值冒充五种子结果。

MTC 原图嵌入含四个 N×N 参数矩阵，参数、梯度、Adam 状态均为二次空间。
实现先检查资源预算（`--mtc-memory-gib`，默认 16 GiB），超限保存 `resource_exceeded`。
预算是估计值，不保证 GPU 一定容纳；实际内存不足另记状态。不会仅为 MTC 自动缩减轨迹。
若完整数据无法运行 MTC，可为**主实验与所有基线同时**设置相同子集：

```bash
python -u experiment/main.py --max-cases 5000 --population-seed 42 --seeds 42 43 44 45 46
python -u experiment/external_baselines.py --max-cases 5000 --population-seed 42 --seeds 42 43 44 45 46
```

该选项按排序后的有效原始 ID 固定均匀抽样，重新拟合该共同子集的特征，并保存 ID 和哈希。
报告子集实验时应明确标注样本范围；不能与全量 DMCHI 分数放在同一公平对比中。

## MTC 源码移植说明

参考用户提供的 `MTC-master.zip`，原作者仓库为 <https://github.com/cosmosnuo/MTC>。
`mtc_reference/` 保存原文件及 SHA256（Python 源码以 `.py.txt` 归档，不参与导入）。
当前 PyTorch 移植保留三视图、原始稠密图嵌入、GCN 融合和最终 KMeans，不使用 DMCHI 的超实例、GAT 或业务规则。
稠密归一化邻接乘法实现原 GraphConv，避免依赖旧版 DGL。

发布源码存在影响训练的问题，当前实现作了以下显式修正：

- 双线性解码器输出 logits 与 BCEWithLogitsLoss 配套，移除重复 sigmoid。
- 正负类别权重覆盖三视图；设备选择和最终 KMeans 使用显式种子。
- 原谱项经过 round/NumPy 特征分解，不能把梯度传至图嵌入。默认 `source_detached` 保留取整造成的零梯度行为；移植中的对称谱算子用于避免原非对称算子产生复数特征向量。

可选 `--mtc-spectral-mode soft_adjacency` 在对称连续邻接上计算可微 trace 项，但这是尚未据论文公式核实的修改，结果会单独标为 `MTC (soft-adjacency correction)`，不混入默认 MTC。
两种模式均写入配置和结果；当前移植**不能声称与原始发布代码数值完全一致**，论文应披露所用模式及上述修正。

## 输出与检查

每次运行新建 `experiment_runs/run_NNN/`，保存根配置、数据清单、代码快照和总表。
每个数据集/方法/种子的详细输出位于该次运行的：

```text
_work/result/external_baselines/
    baseline_raw.csv / .json / .npz
    baseline_summary.csv / .json / .npz
    Dataset1/concat/seed_42/
        config.json
        history.jsonl
        trace_labels.csv
        result.npz
        algorithm.json
        metrics.csv / .json / .npz
        evaluation/
```

神经网络另保存 `model.pt`，原始标签始终附带唯一 ID；距离矩阵另缓存为 NPY。
每完成一个种子即更新原始表及汇总表，运行中断后仍可读取此前完成部分。
没有完整种子的汇总保留已完成数量，均值/标准差留空。

本地小日志验证：

```bash
python -m unittest discover -s experiment -p "test_*.py" -v
```
默认方法为 FC-KMeans、Sequence K-medoids、DEC、Entropic Clustering；MTC 仅显式指定时运行。新增方法详见 [Entropic Clustering 接入说明](../../new/ENTROPIC_BASELINE.md)，可用 `python -u new/run_baselines.py --methods entropic` 单独补跑。

