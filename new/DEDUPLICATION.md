# 运行内去重与评价复用

`main.py`、`ablation.py`、`sensitivity.py` 默认启用去重；现有运行命令无需更改。
它减少实际计算次数，保留全部配置 × 种子的独立结果行和五种子统计。
缓存只存在于新建的当前 `experiment_runs/run_NNN/`，不会从其他历史运行或失败目录中自动取分数。

## 两层复用

1. **聚类**：相同原始日志/特征哈希、三张输入矩阵、节点顺序、原始 ID/成员映射、成员数、规范化权重、
   K、中心方法、候选规则/请求数量、PAM 迭代上限、种子和实现哈希，只计算一次。
   组名和变体编号不进入缓存键：例如 Full 配置在 A/B/D 中重复出现时可以复用。
2. **质量评价**：相同原始 ID→整数标签映射、日志/特征哈希、完整评价协议、评价器/适配器代码及包版本，
   只运行一次轮廓系数和流程发现/质量评价。不同整数标签编号不会擅自当作同一结果重映射。

当前评价器的抽样由 `PROTOCOL.sample_seed` 决定，运行种子只作元数据。
所以不同聚类种子若产生完全相同的原始标签，也能共享确定性的评价；各目标结果仍记录自己的种子，保留来源种子。
这样得到的跨种子零标准差表示这些种子得到了相同分区，不代表额外做了多次独立流程发现。

失败/partial 或核心指标缺失的质量评价不写入缓存。实际评价内部异常不捕获重试。
缓存文件有内容哈希校验，只在写入完成后发布；损坏条目会导致重新计算，保留损坏证据而不信任它。
完整且正确的聚类计算可以缓存，即使它之后的流程评价失败；后续仍须重新完成评价才有有效指标。

## 效率消融继续单独计时

正式消融 C/E 组、敏感性的 candidates 组以及旧探索的 assignment 组，都会实际执行各次聚类/筛选/分配，
以保留这些配置各自的运行时间；它们只复用相同标签对应的质量评价。
Top-1/3/5/10/20/All 不会仅因标签相同就捏造为零耗时。

其他配置命中聚类缓存时：

- `clustering_reused=true`，`clustering_timing_measured=false`；
- `clustering_seconds`、中心选择/候选筛选/分配时间留空，不将读取缓存的时间当作算法时间；
- `source_clustering_seconds` 与 `clustering_reused_from` 指向原测量。

评价命中时，`evaluation_reused=true`，`evaluation_seconds` 留空，另记录原测量及缓存读取耗时。
每组汇总另给出复用种子数和实际测量聚类耗时的种子数。
如果某个运行时间统计缺少完整实际测量，它的均值/标准差会留空；质量指标仍按原五种子规则汇总。

如需所有方法各自独立测量时间，可禁用去重：

```bash
python -u new/ablation.py --no-dedup
python -u new/sensitivity.py --no-dedup
```

## 查看真实节省次数

终端每个结果行会显示 `reused=none`、`evaluation`、`clustering` 或 `clustering+evaluation`。
行数仍代表逻辑配置数，不能再将终端行数等同于实际计算次数。

每次运行根目录保存：

```text
experiment_runs/run_NNN/
    deduplication_summary.json
    deduplication_summary.csv
    deduplication_summary.npz
    _work/_dedup/
        clustering/<key>/
        evaluation/<key>/
```

统计包含 clustering/evaluation 的 requests、computations、reuses。
computations 是实际计算尝试次数，包括未能成功完成的尝试；命中完整缓存才计入 reuses。
实际节省多少取决于原始标签重复情况，不预先固定为某个数字。

每个配置仍保存自己的 `config.json`、`result.npz`、`trace_labels.csv`、关系清单和评价目录。
`reuse.json` 和 `evaluation/evaluation_cache_reference.json` 记录缓存键、来源目录及来源种子。
复用的 Petri Net 与标签文件会复制到目标目录，并更新显示名称、种子和目录元数据，不覆盖来源。
