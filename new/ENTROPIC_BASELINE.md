# Entropic Clustering 基线

默认外部基线现为 FC-KMeans、Sequence K-medoids、DEC、Entropic Clustering。MTC 仍仅显式指定时运行。在项目根目录执行：

```bash
# 仅补跑新增方法：六数据集、五种子、K=5
python -u new/run_baselines.py --methods entropic --seeds 42 43 44 45 46

# 仅 BPI Challenge 2012
python -u new/run_baselines.py --methods entropic --datasets Dataset1 --seeds 42 43 44 45 46

# 全部四种默认基线
python -u new/run_baselines.py --seeds 42 43 44 45 46
```

Dataset1–6 依次为 BPI Challenge 2012、2013、2017、2019、Hospital Billing、Permit Log。其他三种方法已完成时可仅补跑 `entropic`，比较时需核对原始轨迹范围和评价配置一致。

## 算法与公平性

采用用户提供 ZIP 中的模型驱动随机轨迹聚类，固定 `variant=regular`、`initialization=++`、`opt=trace`，保留基于随机 DFG 与 Entropic Relevance 的原始分配机制。论文：Peeperkorn, De Smedt, De Weerdt, *Model-driven Stochastic Trace Clustering*, DOI: 10.1016/j.is.2026.102697。

输入为共同有效原始轨迹的活动 Token 元组及真实频率；频率降序、Token 元组字典序稳定排序；固定 Python random 种子。每个变体只能属于一个簇且频率守恒，然后展开到全部唯一原始轨迹 ID。变体不足 K 或未形成 K 个非空簇时明确记录失败或退化，不减少样本、不替换算法。

最终标签调用统一 `trace_evaluation.evaluate_original_traces`：同一原始轨迹特征空间和 Silhouette 抽样协议，以及相同 Inductive Miner 噪声参数、Fitness、Precision、Simplicity。算法内部 DFG 用于聚类，最终流程质量从原始轨迹簇重新发现 Petri Net 后评价。

## 源码适配与记录

原始算法保存在 `experiment/baselines/entroclus/`，适配器是 `experiment/baselines/entropic.py`。`source_manifest.json` 记录 ZIP 和源码原始/适配后哈希；运行另外记录实际源码哈希。适配限于相对导入、行尾规范化、补全 `get_ER` 缺失右括号、初始化权重全零时均匀随机选择。保留原 ER 概率下限 `1e-10` 和常规分配目标。

适配器一一编码活动，避免真实活动 `BOS`/`EOS` 与边界标记冲突，活动名中的连字符保持无歧义。随机状态在算法退出后恢复。

每次运行创建独立 `experiment_runs/run_NNN/`。结果位于 `_work/result/external_baselines/Dataset*/entropic/seed_*/`，包含配置、`algorithm.json`、历史、原始 ID 标签 CSV、NPZ、流程评价产物和指标 CSV/JSON/NPZ；结果根目录保存五种子均值和样本标准差。

复用项目现有环境，不安装 ZIP 中 Windows Conda 导出形式的 `requirements.txt`。基线自身需要 NumPy、PM4Py、NetworkX、Matplotlib；统一入口仍需现有 PyTorch 等依赖。服务器应同步本次 `new/` 和 `experiment/` 改动，包括整个 `experiment/baselines/entroclus/`。正式全量实验结果需在服务器运行后获得。
