# 新版参数敏感性：仅真实 BPI Challenge 2012

默认开启[运行内去重](DEDUPLICATION.md)。逻辑配置和五种子记录保留，实际重复评价减少；candidates 组仍逐配置实际计时。

若出现 `evaluate_original_traces() got an unexpected keyword argument 'dataset_label'`，表示新入口与服务器上的评价模块接口版本不一致。
同步当前整个 `new/` 目录（包含 `evaluation_compat.py`）；它通过函数签名识别新旧接口，旧接口不传显示名参数，
只在评价完成后补齐真实数据集名称，不改变原始轨迹、流程发现或四指标定义，也不会捕获并重试评价内部的 TypeError。
快速核查实际加载位置及兼容模式，不读取日志或启动实验：

```bash
python -u new/sensitivity.py --check-evaluator
```

`dataset_label_handling` 为 `native` 或 `legacy_metadata_adapter` 均可运行。
旧失败运行不自动变成有效结果，需新建运行重新评价；汇总中全失败配置显示 failed，不再误标 evaluated。

先审计编辑距离与阈值触发情况：

```bash
python -u new/sensitivity.py --audit-only
```

运行全部敏感性（默认 42、43、44、45、46 五个种子）：

```bash
python -u new/sensitivity.py --seeds 42 43 44 45 46
```

仅运行一组：

```bash
python -u new/sensitivity.py --groups weights
python -u new/sensitivity.py --groups candidates
python -u new/sensitivity.py --groups pmax
python -u new/sensitivity.py --groups lower upper
```

入口复用 `dataset_identity.verify_bpi2012`，校验 XES 内部 DOI、活动及原始规模，保存真实名称、路径和 SHA256。
内部 Dataset1 对应 BPI2012 业务规则；正式输出标记 **BPI Challenge 2012**，重新生成本次配置与结果，历史试运行不自动并入。
当前文件为 BPI2012 loan application log：原始 13,087 条轨迹、262,200 个事件、24 种活动；按现有有效轨迹条件保留 13,087 条。
校验使用 XES 内部 DOI 与活动名，不通过改文件名将其他年份日志冒充本数据集。
单种子、子集或非 K=5 的程序调试均标为 preexperiment。

## 固定参照与控制

最终 K=5；PAM 原始成员数加权；参照 p_max=5、d_min=2、d_max=50、候选最终中心 Top-5、权重 (.8,.1,.1)。
局部划分固定种子 42，生成一次，所有变体保留相同超实例数量、行顺序、全部原始成员及最终 K。
模型不使用 GAT、DEC、KNN 图；运行种子控制 PAM 初始化。

预先生成全部 p_max/阈值控制配置的代表，再以其并集冻结一份词汇表。即使 `--groups` 只选一项，
也使用同一控制网格定义词汇表，避免运行顺序改变特征列。
标准化器只在参照多质心表示上拟合一次，各参数配置共用 mean/scale。
相同代表选择配置复用相似度矩阵，权重与候选数变化不重新生成三视角矩阵。
不同代表配置重算各自的相似度，但检查原始成员映射与超实例数量保持不变。

## W：六组权重 + 一个补充对照

| 配置 | CF | ORG | PER |
| --- | --- | --- | --- |
| W1 | .5 | .25 | .25 |
| W2 | .6 | .2 | .2 |
| W3 | .7 | .15 | .15 |
| W4 | .8 | .1 | .1 |
| W5 | .9 | .05 | .05 |
| W6 | 1 | 0 | 0 |
| WS_PER（补充） | .1 | .1 | .8 |

WS_PER 单独归入 weight_control，不冒充第七个主要权重配置，不遍历完整三维网格。
可用 `--no-per-control` 只保留六个主配置。结果用于检验参照是否合理，不按测试分数自动选最优权重。

## KC：候选最终中心数

`k_c = 1,3,5,10,20,All`，严格指**已经选出的 K 个 PAM 中心中，每个超实例保留多少中心**。
采用 `centers_topk` 模式；不复用旧“全部超实例近邻与中心求交集”的定义。
保存 requested_kc 和 effective_candidate_centers。K=5 时实际为 1、3、5、5、5、5；大于 K 的值不会产生额外中心。

候选按与最终分配相同的融合相似度排序，至少有一个中心，Fallback 为零。
Top-1 已保留最高分中心，故当前所有 k_c 均应与 All 标签相同；中心锚点与并列排序也固定。
代码按种子核对相同中心、相似度、原始成员，并输出标签一致率及四指标差值。
因此不能预设或宣称 Top-5 存在质量—效率折中。若要让候选筛选改变质量，必须另行定义不同筛选准则，属于方法变更。

记录实际候选缩减率、候选排序与分配的分数读取量、Fallback、聚类/中心选择/筛选/分配时间。
这里先生成稠密矩阵，中心排序本身需要 n×K 的融合分数；缩减后续比较数不等于减少三视角相似度计算。
筛选可能比 All 更慢，按实测报告，不预设提速。

## P：最大代表质心数

`p_max = 1,2,3,5`；只改变同一局部子簇最多保留多少代表，原始超实例成员和数量不改变。

同时报告三种不同“保留”概念：

- representative_count / representative_trace_ratio：选出的唯一代表原始 ID 数，以及相对有效原始轨迹数的比例。
- original_trace_retention_ratio：超实例成员映射保留的原始轨迹比例，完整方案应为 1，不能把仅评价代表当作保留全部轨迹。
- within_hyper_sequence_coverage_ratio：原始成员的活动序列被本超实例某代表活动序列覆盖的比例。

每个局部子簇的实际代表数、CF 编辑距离调用数量、相似度生成时间及四项核心指标均保存。

## L/U：编辑距离双阈值

分别变化，下限 `1,2,3` 固定上限 50；上限 `20,30,50,75` 固定下限 2。
参照 p_max=5 不变。使用未归一化的**活动 Token** Levenshtein 操作次数，严格 `d_min < d < d_max`。

距离分布审计限定在实际选择范围：同一固定局部子簇中的候选，不计算全日志所有跨簇轨迹对。
同时保存：

- 去重候选变体对的分布（不含相同变体）；
- 按局部原始次数加权的原始轨迹对分布（相同变体对记距离 0）；
- pair_count、均值、分位数、最小/最大值及完整直方图。

候选排名沿用主实现：特征文件的权威频率、平均 Token 距离、Token 元组、原始 ID；局部 JSON 频率不参与决定。
精确距离矩阵只构建一次，在参数组合间复用，默认单局部矩阵预算 2 GiB（`--distance-memory-gib`）。
排名顺序与原选择器一致；不使用随机抽样距离或活动名字符级距离。

每个配置按局部子簇记录：

- 实际检查的候选数、发生距离检查的候选数；
- lower_rejected_candidates（存在距离 <= d_min）；
- upper_rejected_candidates（存在距离 >= d_max）；
- both_rejected_candidates 及 lower_only / upper_only；
- 达到 p_max 后未检查的数量，不把这些候选误计为距离拒绝；
- 最终代表数、超实例数、选择期间的距离缓存读取量。

拒绝计数按候选计，同一候选可同时违反上下限，不能简单相加当作独特拒绝总数。
阈值触发率分母是实际与已有代表作过比较的候选，不含各簇第一个自动接受的代表。

默认对**零触发的非参照阈值**跳过五种子聚类/流程评价，保存 skipped_inactive_threshold 及原因，指标留空。
参照 d_min=2/d_max=50 保留，以提供完整方法的比较基线。
“几乎不触发”的 cutoff 不凭空指定；可显式设为 1%：

```bash
python -u new/sensitivity.py --groups lower upper --min-trigger-rate 0.01
```

若需要完整复核所有候选值：

```bash
python -u new/sensitivity.py --groups lower upper --run-inactive-thresholds
```

即使某阈值实际拒绝过候选，最终代表集合仍可能与参照完全相同；此情况另有 representation_identical_to_reference 标记。
不预先认定 1/2/3 或 20/30/50/75 均为重要参数，需要依据真实数据审计判断。

## 输出与统计

23 个主要配置（6+6+4+3+4），默认再加 1 个 PER 补充，共最多 120 个五种子运行。
零触发筛选会减少实际聚类/流程评价次数。`--audit-only` 不执行 PAM 或四项指标评价。
每次创建独立目录，不覆盖历史记录：

```text
experiment_runs/run_NNN/_work/result/bpi2012_sensitivity/
    dataset_identity.json
    config.json
    threshold_screening.csv / .json / .npz
    sensitivity_raw.csv / .json / .npz
    sensitivity_summary.csv / .json / .npz
    candidate_label_comparisons.csv / .json / .npz
    shared/
        local_subsets.json
        controls.json
        edit_distance_histograms.csv / .json / .npz
        edit_distance_distribution.json
        token_distance_cache/
        shared_feature_scalers.json
        vocabulary.json
        selection_<hash>/
            selection_audit.csv / .json / .npz
            selection_summary.json
            product/
            similarities.npz          # 仅实际需要的代表配置生成
    <group>/raw.* / summary.*
    BPI_Challenge_2012/<group>/<variant>/seed_42/
        config.json
        result.npz
        trace_labels.csv
        hyper_instance_relationships.json
        evaluation/
        metrics.csv / .json / .npz
```

所有请求种子均有效且完整覆盖原始轨迹后，才报告该核心指标均值与样本标准差（ddof=1）。
跳过的配置不产生五种子均值，也不以零分或少量有效种子替代。
代表/阈值审计固定且只算一次，复制到各运行作为输入元数据，不伪称其五个种子有独立随机性。
终端仍仅显示 Silhouette、Fitness、Precision、Simplicity 及运行状态；其他统计写文件。

与此前消融的关系：`ablation.py` 的 C/E 组保留了明确标记的旧超实例邻域定义以诊断 Fallback；
本参数敏感性严格采用当前“最终中心数”定义。两种模式的 Fallback/效率统计不可直接混成同一 k_c 结果。
中断后使用 `python -u new/sensitivity.py --resume experiment_runs/run_XXX`，详见 [续跑说明](RESUME.md)。

