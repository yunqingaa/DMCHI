# 多质心超实例 + 多视角相似度聚类

默认已开启运行内去重：完整配置表保留，重复计算与相同标签的流程评价复用，见 [DEDUPLICATION.md](DEDUPLICATION.md)。

这是 `new/` 中的独立版本，复用 `experiment/` 的特征提取、多质心选择、三视角定义及原始轨迹评价器。
原 DMCHI 代码保持不变。本版本的后半段由相似度融合与 K-medoids 完成，不运行 GAT、DEC 或神经网络两阶段训练。
运行依赖 NumPy、SciPy、scikit-learn、pandas、PM4Py、python-Levenshtein；此入口不需要 PyTorch。

## 运行

在项目根目录运行六数据集、五种子：

```bash
python -u new/main.py --seeds 42 43 44 45 46
```

默认最终 K=5、每个局部子簇最多 p_max=5 个代表、候选最终中心数 5，视角权重为 (0.8,0.1,0.1)。
多质心选择沿用原频率排序及严格编辑距离约束 `2 < d < 50`，不会强行补满代表。
局部划分固定种子 42，五个运行种子用于后续 PAM 中心初始化。

```bash
# 指定视角权重：Control-flow, Organizational, Performance；自动归一化
python -u new/main.py --weights 0.5 0.3 0.2

# 只运行一个数据集
python -u new/main.py --datasets Dataset2 --seeds 42

# 使用固定共同原始轨迹子集
python -u new/main.py --max-cases 5000 --population-seed 42
```

子集实验和全量实验必须分开报告。与原 DMCHI 比较时，需使用相同原始轨迹范围、局部划分、多质心参数和词汇表范围。
一次只选部分数据集时，词汇表范围也仅包含这些数据集；默认六数据集运行会先生成全部所需质心文件，再显式构建共同词汇表并保存哈希。

## 相似度和加权融合

保持原 `build_graph.compute_similarities` 的定义：

1. **Control-flow Similarity**：两个超实例所有代表对之间最小的长度归一化活动 Token Levenshtein 距离，转为 `1-distance`。
2. **Organizational Similarity**：资源集合 Jaccard 与标准化组织特征的余弦相似度映射的加权组合，原 `eta=0.5`。
3. **Performance Similarity**：标准化四维性能特征间的 Pearson 相关系数，映射为 `(1+rho)/2`。四维为总时长、平均间隔、最大间隔、间隔变异系数；常量向量按原实现处理。

三张矩阵独立计算、保存，均对称且位于 [0,1]，对角为 1。融合为：

```text
S = w_cf * S_cf + w_org * S_org + w_per * S_per
w_cf + w_org + w_per = 1, each weight >= 0
```

权重为显式参数，不利用评价分数或标签自动调参。

## 候选、中心与分配

- 使用 `D=1-S`，在全部超实例中选择 K 个 medoid 中心。PAM 优化目标为
  `sum_H |members(H)| * min_center D(H,center)`，按每个超实例的原始轨迹数加权，不按质心轨迹数加权。
  相似度诱导的距离不要求满足三角不等式；PAM 使用距离矩阵进行局部单交换优化，最大 100 次交换，不保证全局最优。
- 默认 `centers_topk`：对每个超实例按融合相似度排序这 K 个**最终中心**，保留 min(k_c,K) 个，再取最高相似度者。
  不使用 GAT/KNN 图，也不在全部超实例中先选邻域。k_c>=1 保证候选非空，此模式不触发 Fallback。
- medoid 超实例归属其自身中心，确保同距离情况下 K 个中心均有成员；其他并列按中心行号选择。
  全部距离为零时会保存明确的退化标记，不声称数据存在可分离结构。
- k_c 大于 K 时按 K 截断。当前筛选与分配用同一分数，Top-1 已包含最高分中心，标签与 All 相同；不能据此声称质量改善。
- 保留旧的 `neighbors` / `neighbors_no_fallback` 显式选项：在全部超实例中选近邻、与中心求交集，空时回退或保留未分配。
  前一轮 A–E 消融仍明确使用这个旧定义来诊断 Fallback；它与本轮“候选最终中心数量”敏感性不是同一个参数。

**完整保留原始超实例关系**：超实例的全部原始轨迹成员整体分配，最终标签为
`y(trace)=y(hyper-instance)`。每条有效原始轨迹恰好出现一次，不只评价代表轨迹。
代表清单、成员清单、超实例标签及最终原始轨迹标签均保留。

## 相同评价接口

核心指标仍为 **Silhouette、Fitness、Precision、Simplicity**，全部调用
`trace_evaluation.evaluate_original_traces`，使用相同原始特征空间、固定轮廓系数抽样规则、
Inductive Miner 参数、Petri Net 评价实现和按原始轨迹数量加权的汇总规则。

CH、DB、CSR、must-link/cannot-link 满足率保留为文件中的辅助指标，终端不显示。
CSR 沿用超实例级业务规则诊断及原实现的无规则时返回 0、保留四位小数约定。
规则只作诊断，不改变本版的聚类分配，不进行规则损失训练。

## 结果与复现

每次新建 `experiment_runs/run_NNN/`，配置、数据哈希、代码快照、汇总表不覆盖历史运行。
详细结果位于：

```text
_work/result/similarity_dmchi/
    config.json
    vocabulary.json
    similarity_raw.csv / .json / .npz
    similarity_summary.csv / .json / .npz
    Dataset1/
        similarities.npz
        seed_42/
            config.json
            optimization_history.json
            result.npz
            trace_labels.csv
            hyper_instance_relationships.json
            representatives.json
            metrics.csv / .json / .npz
            evaluation/
```

`similarities.npz` 保存三个视角矩阵、超实例 ID、原始轨迹映射、成员数、代表数、源文件哈希和词汇表哈希。
`result.npz` 另保存融合矩阵、归一化权重、中心行号、候选近邻、实际可选中心掩码、回退标记及最终原始轨迹标签。
`hyper_instance_relationships.json` 同时保存每个超实例的多质心、全部原始成员和最终簇标签。

每完成一个种子更新原始表及汇总；只有全部请求种子有效时才输出该指标的均值和样本标准差（ddof=1）。
失败单独保存，不能用零分或少数种子的均值冒充五种子结果。

测试（小日志实际预处理、相似度聚类、原始流程评价和归档）：

```bash
python -m unittest discover -s new -p "test_*.py" -v
```

正式 A–E 消融只用经过内容校验的 BPI Challenge 2012、五种子，见 [ABLATION.md](ABLATION.md)。
运行 `python -u new/ablation.py` 或 `python -u new/experiments.py`。
旧探索网格见 [EXPERIMENTS.md](EXPERIMENTS.md)，须显式加 `--exploratory`。
四种默认基线使用 `python -u new/run_baselines.py`：FC-KMeans、Sequence K-medoids、DEC、Entropic Clustering。新增方法可单独用 `--methods entropic` 补跑，见 [运行说明](ENTROPIC_BASELINE.md)。
单次主实验也可通过 `--center-method pam|frequency|farthest|random` 和
`--assignment-mode centers_topk|neighbors|neighbors_no_fallback|all` 选择中心与分配方法。
参数敏感性现使用真实 BPI2012、五种子，运行 `python -u new/sensitivity.py`，见 [SENSITIVITY.md](SENSITIVITY.md)。
中断续跑：消融与敏感性实验支持 `--resume [运行目录]`，详见 [续跑说明](RESUME.md)。

