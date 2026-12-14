# ???????

?? A?E ??????? BPI Challenge 2012??????? `python -u new/ablation.py` ? `python -u new/experiments.py`?? [ABLATION.md](ABLATION.md)???????????????? `--exploratory` ???????????

# 新方案的三组补充实验

在项目根目录执行：

```bash
python -u new/experiments.py --exploratory --seeds 42 43 44 45 46
```

默认六数据集、最终 K=5、五种子。每个数据集先固定原始轨迹、局部子簇、多质心、词汇表及三张相似度矩阵，
再运行各配置。所有设置保留完整超实例关系，在同一原始轨迹集合上使用现有四项核心指标和 Inductive Miner。
每个变体/种子有独立结果目录，不能读取上一配置的图或聚类标签。共享相似度文件的 SHA256 在所有结果中记录。

## 1. 权重敏感性：`weights`

权重顺序固定为 **Control-flow、Organizational、Performance**。
以 **(0.8, 0.1, 0.1)** 为待验证参照，不预设它是最优权重。
固定 PAM 中心选择及近邻分配，仅改变融合权重。

默认 13 组：

| 权重组合 | 用途 |
| --- | --- |
| (0, .5, .5)、(.2, .4, .4)、(.4, .3, .3)、(.6, .2, .2) | 逐步增加控制流权重 |
| (.7, .15, .15)、(.8, .1, .1)、(.9, .05, .05)、(1, 0, 0) | 检查 .8 周围稳定性及单视角极端 |
| (.1, .8, .1)、(.1, .1, .8) | 对照偏重其他视角 |
| (.8, .2, 0)、(.8, 0, .2) | 固定控制流权重，分别去除性能/组织视角 |
| (1/3, 1/3, 1/3) | 等权参照 |

可选择更密的 simplex 网格，步长 .1 对应 66 个非负和为 1 的组合，再加等权，共 67 组：

```bash
python -u new/experiments.py --exploratory --studies weights --simplex-step 0.1
```

也可自定义权重（参照 .8/.1/.1 与等权始终自动补入并去重）：

```bash
python -u new/experiments.py --exploratory --studies weights --weight 0.7 0.15 0.15 --weight 0.8 0.1 0.1 --weight 0.9 0.05 0.05
```

保存各组五种子均值/样本标准差，以及每个种子相对 .8/.1/.1 的四项指标差值。
用这些结果判断性能和邻域稳定性；不要以同一测试数据挑选最高分后再声称权重已独立验证。
代码不会按单个指标自动选“最佳权重”，主实验默认等权也不自动改变。

## 2. 最终中心选择消融：`centers`

固定权重 (.8,.1,.1)、最终 K、相同融合矩阵、候选邻域和分配规则，仅更换最终超实例集群的中心选择：

| 方法 | 规则 |
| --- | --- |
| `pam` | 按超实例原始成员数加权的 PAM K-medoids，最多 100 次交换 |
| `frequency` | 选择原始成员数最多的 K 个超实例；并列按固定超实例行号 |
| `farthest` | 先选成员数最多者，再逐次选到已选中心最小距离最大的超实例 |
| `random` | 依据该次实验种子无放回均匀选择 K 个超实例 |

这里的 frequency 指**超实例原始成员数**，不是代表轨迹频率之和。
这是最终集群中心消融，与 `experiment/` 中“每个局部子簇内多质心代表选择”的消融不同。
所有中心由真实超实例构成；统一的中心锚定和标签传播规则保持 K 个非空集群。
随机性来自 PAM/随机初始化，确定性方法的跨种子标准差为零也如实保存。

```bash
python -u new/experiments.py --exploratory --studies centers
```

## 3. 候选分配消融：`assignment`

固定权重 (.8,.1,.1) 和相同种子选出的 PAM 中心，对照：

- `all_centers`：不筛选候选，直接在全部中心中选择融合相似度最高者。
- `neighbors_k5`：取 top-5 超实例近邻，与中心求交集；交集为空时回退到全部中心。

也可比较多个邻域大小：

```bash
python -u new/experiments.py --exploratory --studies assignment --candidate-ks 1 3 5 10
```

配对比较会核对相似度哈希、中心索引和原始成员映射；任一不同则报错，避免把中心变化误算为分配影响。
辅助文件保存原始标签是否完全相同、变化轨迹数、变化超实例数、原始轨迹 ARI、四项核心指标差值、
回退比例、候选中心数，以及中心选择/近邻筛选/分配/整体聚类耗时。

**当前规则下预期标签完全相同**：如果近邻集合包含任何中心，全局最近中心必在其中（并列排序相同）；
如果没有任何中心，就回退到全部中心。因此这里检验分配等价性及实现行为，不能预设筛选会提高聚类质量。
时间是小规模矩阵上的实际测量，Python 筛选开销可能使筛选更慢；不把筛选机制直接声称为提速。
候选分配配对固定相同中心，不额外在分配阶段执行中心更新。

## 输出、规模与运行方式

默认 13 权重 + 4 中心方法 + 2 分配方式，共 19 个配置；六数据集、五种子为 **570 个完整评价**。
上述默认命令会运行完整六数据集；流程发现/评价可能占主要耗时。
可先选择一个数据集或一组实验：

```bash
python -u new/experiments.py --exploratory --datasets Dataset2 --studies assignment --seeds 42
python -u new/experiments.py --exploratory --max-cases 5000 --population-seed 42
```

每次创建独立 `experiment_runs/run_NNN/`，详细文件为：

```text
_work/result/similarity_experiments/
    config.json                      # 全部配置网格及参考定义
    vocabulary.json
    experiment_raw.csv / .json / .npz
    experiment_summary.csv / .json / .npz
    shared/Dataset1/similarities.npz  # 所有配置共用的冻结矩阵及成员映射
    weights/
        raw.* / summary.*
        reference_comparisons.*
    centers/raw.* / summary.*
    assignment/
        raw.* / summary.*
        paired_comparisons.*
    Dataset1/<study>/<variant>/seed_42/
        config.json
        result.npz
        optimization_history.json
        trace_labels.csv
        hyper_instance_relationships.json
        representatives.json
        metrics.csv / .json / .npz
        evaluation/
```

每完成一个种子更新检查点；参考配置尚未完成时差值暂记 unavailable，之后补全。
只有所需种子全部有效时才输出该指标均值和样本标准差（ddof=1）；失败不计为零。
终端仍只显示四项核心质量指标及配置/运行状态，其余诊断保存至文件。
