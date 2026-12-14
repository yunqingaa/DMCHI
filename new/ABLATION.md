# 正式消融：BPI Challenge 2012，五个随机种子

默认开启[运行内去重](DEDUPLICATION.md)：85 条逻辑运行仍保留，重复配置及相同原始标签的评价不再重复计算；C/E 组继续实际计时。

默认正式入口：

```bash
python -u new/ablation.py --seeds 42 43 44 45 46
```

`python -u new/experiments.py` 同样进入该正式实验。旧探索权重网格须显式使用
`python -u new/experiments.py --exploratory ...`，不再作为默认正式消融。

只做一组，例如最重要的多质心表示消融：

```bash
python -u new/ablation.py --groups A
```

## 数据身份与历史结果

仅接受原始 **BPI Challenge 2012**。入口读取 XES 内容，检查内部 DOI
`3926db30-f712-4394-aebc-75976070e91f`、`A_SUBMITTED/A_ACCEPTED/O_CREATED` 活动及
13,087 条原始轨迹、262,200 个事件、24 种活动。路径或文件名即使写成 2012，内容不符也会拒绝。
真实名称、绝对路径、文件 SHA256、原始/有效数量、活动词汇表及日志元数据保存到 `dataset_identity.json`。

`Dataset1` 仅为兼容原业务规则接口的内部 ID。正式 CSV、终端、评价配置中的数据集名称为
`BPI Challenge 2012`，同时记录内部 ID。根数据清单也记录真实显示名与原始日志身份。

历史编号 Dataset1 不能证明日志身份。此前实际 BPI2013 的 7,553 条有效轨迹单种子结果只能作为
**BPI2013 预实验**，不复制、改名或混入本次 BPI2012 正式结果。运行重新生成特征检查、局部划分、代表和相似度，
不导入历史聚类结果。被复制的特征缓存必须匹配原始文件 SHA256 和人口范围，否则重新生成。

## 共同控制

- 最终 K=5、中心数=5；训练/选择运行种子 42–46。
- 有效原始轨迹与局部划分只生成一次；局部划分固定种子 42，所有有效原始轨迹均保留。
- 多质心最多 p_max=5，沿用频率排序、Token 编辑距离严格界 `2 < d < 50`。
- 所有配置使用同一控制流词汇表、资源词汇表及四维性能定义。
- 标准化器只在 Multi-centroid 的原始超实例特征上拟合一次；Single/Multi 共用同一 mean/scale。
- 除指定消融变量外，固定权重 (0.8,0.1,0.1)、Top-5 超实例近邻、PAM 及最大融合相似度分配（含回退）。
- 保留超实例所有原始成员，最终按原始轨迹评价 Silhouette、Fitness、Precision、Simplicity。
  流程发现固定现有 Inductive Miner 协议；辅助 CSR/CH/DB 等只写文件。

## A：多质心表示

| 编号 | 表示 |
| --- | --- |
| A1 | Single-centroid，每个超实例取频率最高代表 |
| A2 | Multi-centroid，保留原多质心集合 |

Single 取完整选择器中第一个代表，即特征文件中权威序列频率最高者；频率相同时沿用主实验的
平均 Token 距离、Token 元组和原始 ID 排序。Single 的代表是 Multi 集合的子集。
两组的局部划分、超实例数量、行顺序、原始成员映射、最终中心数量和最终 K 均经程序核对；不会重新划分局部簇。
两组相似度分别重算，采用相同特征定义、词汇表和标准化器。保存实际每个超实例的代表数。

## B：多视角相似性

| 编号 | 配置 | CF | ORG | PER |
| --- | --- | --- | --- | --- |
| B1 | CF-only | 1 | 0 | 0 |
| B2 | CF+ORG | .8 | .2 | 0 |
| B3 | CF+PER | .8 | 0 | .2 |
| B4 | Equal fusion | 1/3 | 1/3 | 1/3 |
| B5 | Full multi-view | .8 | .1 | .1 |

共用 Multi-centroid 的三张矩阵，仅改变融合权重。所有矩阵保存在 `shared/multi/similarities.npz`。

额外保存：

- 各视角**非对角独特超实例对**的原始分数、分位数、直方图、零/一比例。
- 视角间 Pearson 和 Spearman 相关；常量向量的相关记 null，不虚构为零。
- 每个 B 配置、每个种子的各单视角 top-5 邻域与融合邻域的 Jaccard、变化数量、一致标记。
- 固定该次 PAM 中心后，各单视角与融合视角的中心排序、首选中心一致性、Kendall tau 与分数 Spearman。
  排序相同不自动等同于该视角提供独立信息，应结合原始分数和相关性判断。

## C：候选筛选

| 编号 | 候选 | 中心 |
| --- | --- | --- |
| C1 | All centers | PAM |
| C2 | Top-5 超实例近邻与中心的交集，空时回退 | PAM |
| C3 | Top-10 超实例近邻与中心的交集，空时回退 | PAM |

同一运行种子的中心必须相同，程序会核对中心索引、融合矩阵和原始成员映射。
除四项核心指标外，保存候选中心比较次数、全中心比较次数、缩减比例、邻域排序读取量、
相似度生成次数、各阶段耗时及 Fallback 次数。

**计数区分计算与读取**：本实现先生成稠密三视角矩阵。
相似度生成包括每视角 n(n−1)/2 个非对角对，以及 CF 的实际代表对 Token 编辑距离调用数；
C1–C3 的该项相同，种子分配阶段不会重新计算三视角相似度。
Top-k 排序仍读取完整融合矩阵，不能把候选中心的比较次数缩减说成相似度生成次数缩减。
分配比较计数不包括中心锚点（中心固定归属自身）；缩减率以 `(n−K)×K` 为基准。
运行时间可能因 Python 筛选开销而增加，应按实测报告，不预设提速。

## D：最终中心选择

| 编号 | 方法 |
| --- | --- |
| D1 | 原始成员数加权 PAM |
| D2 | Frequency：原始成员数最多的 K 个超实例 |
| D3 | Farthest：从成员数最多者开始，逐次选最远者 |
| D4 | Random：按运行种子均匀无放回选 K 个超实例 |

共用同一多质心、相似度矩阵、融合权重、候选和最终分配规则。
确定性 Frequency/Farthest 跨种子相同结果也如实保存；不能为了产生标准差而人为随机化。
此前 BPI2013 的单种子预实验不作为正式结论，也不预设 PAM 会在所有指标上最好。

## E：最终分配

| 编号 | 规则 | 用途 |
| --- | --- | --- |
| E1 | All centers + Maximum similarity | 完整对照 |
| E2 | Top-5 + Maximum similarity + Fallback | 完整方案 |
| E3 | Top-5 + Maximum similarity，无 Fallback | 诊断，禁止作为完整正式方法 |

Top-5 的含义沿用当前实现：**全部超实例中的 top-5 近邻与中心集合求交集**，不是“在恰好 5 个中心中再取 top-5”。
若以后改为后者，K=5 时就是全部中心，E3 也不会出现空候选，不能混用两种定义。

E3 保留未分配标签 `-1`，保存全部原始成员、不删除任何轨迹。
若存在未分配，四项全人口质量指标记 NA，并保存 `evaluation_skipped.json`，不在已分配子集上打分，
也不把 `-1` 作为额外正式簇。若恰好全部分配，可计算完整指标，但仍标记 diagnostic_only、publication_eligible=false。
根运行状态可能因 E3 的预期不完整评价为 partial，应结合变体状态判断，而不是把该行当作完整方法失败。

C/E 配对文件保存原始标签一致率、变化轨迹数、未分配超实例/轨迹数、Fallback 次数及核心指标差值。
各运行还保存原始簇规模和全部关系清单。当前稳定并列排序及空候选回退规则下，C1/C2/C3、E1/E2 预期完全一致。
若一致，结论应为该筛选不改变聚类质量；效率价值须由真实计数和耗时支撑。

## 输出与运行规模

17 配置 × 5 种子，共 **85 次运行/诊断**，只使用一个数据集，不启动六数据集实验。
每次独立创建 `experiment_runs/run_NNN/`：

```text
_work/result/bpi2012_ablation/
    dataset_identity.json
    config.json
    ablation_raw.csv / .json / .npz
    ablation_summary.csv / .json / .npz
    paired_assignment_comparisons.csv / .json / .npz
    shared/
        local_subsets.json
        controls.json
        shared_feature_scalers.json
        single/similarities.npz
        multi/similarities.npz
    view_diagnostics/
        distributions.*
        view_correlations.*
        view_distributions.npz
    A/ ... E/                         # 每组原始表和五种子汇总
    BPI_Challenge_2012/<group>/<variant>/seed_42/
        config.json
        result.npz
        trace_labels.csv
        cluster_sizes.json
        hyper_instance_relationships.json
        evaluation/                  # E3 欠覆盖时不生成
        view_diagnostics/            # B 组邻域与中心排序诊断
```

每完成一个种子更新检查点。核心均值/样本标准差只在所有请求种子均完整覆盖且指标有效时输出。
诊断统计即使 E3 欠覆盖也可汇总，包含未分配数量，不会把缺失指标计作零。

调试可显式运行单种子/子集；会标记 **preexperiment**，不自动当作五种子正式结果：

```bash
python -u new/ablation.py --groups A --seeds 42 --max-cases 500
```

三种默认外部基线另用 `python -u new/run_baselines.py`：FC-KMeans、Sequence K-medoids、DEC；MTC 仅显式指定时运行。
中断后使用 `python -u new/ablation.py --resume experiment_runs/run_XXX`，详见 [续跑说明](RESUME.md)。

