# 新版 DMCHI 独立代码目录

此目录包含新版主实验、四种默认外部基线、可选 MTC、消融、敏感性、续跑和端到端计时，以及它们依赖的公共实现。保留 `new/` 与 `experiment/` 的内部结构，保证导入、源码归档和续跑逻辑一致。无需依赖此目录之外的原项目代码；原项目文件未修改。

```text
DMCHI_new/
  new/                   新版入口、相似度聚类、实验管理扩展及测试
  experiment/            特征、超实例、统一评价、归档与基线依赖
    baselines/           DEC、K-medoids、Entropic、可选 MTC
  data/                  放置 XES 数据
  requirements.txt       Python 依赖清单（未锁定版本）
  source_manifest.json   打包源码及 SHA-256
```

## 环境和数据

建议使用原实验的 Python 环境，保持库版本一致。新环境要求 Python 3.10 或以上，可用 `pip install -r requirements.txt` 安装依赖；GPU 版 PyTorch 应按服务器环境安装。该依赖表用于安装，不代表已验证所有最新库版本。

原始数据、历史实验结果、缓存和模型权重没有复制。将原项目 `data/` 中六个文件复制到这里的 `data/`（服务器上也可将 `data` 设置为实际数据目录的链接）：

| 编号 | 文件 |
|---|---|
| Dataset1 | BPI_Challenge_2012.xes |
| Dataset2 | BPI_Challenge_2013.xes |
| Dataset3 | BPI_Challenge_2017.xes |
| Dataset4 | BPI_Challenge_2019.xes |
| Dataset5 | Hospital Billing.xes |
| Dataset6 | PermitLog.xes |

编号以本目录源码为准，旧日志若曾改动编号，需要按真实文件核对。

## 运行

先进入本目录，以下命令均在 `DMCHI_new/` 下执行：

```bash
# 六数据集、五种子主实验
python -u new/main.py --seeds 42 43 44 45 46

# 四种默认基线
python -u new/run_baselines.py --seeds 42 43 44 45 46

# 仅在 BPI2012 补跑 Entropic
python -u new/run_baselines.py --methods entropic --datasets Dataset1

# BPI2012 消融和敏感性
python -u new/ablation.py
python -u new/sensitivity.py

# 无评价的端到端计时，仅终端输出
python -u new/time_end_to_end.py --datasets Dataset1
python -u new/time_baselines.py --datasets Dataset1

# 恢复本目录内的运行
python -u new/ablation.py --resume experiment_runs/run_XXX
python -u new/sensitivity.py --resume experiment_runs/run_XXX
```

普通实验会在本目录下创建 `experiment_runs/`。旧运行记录可能包含绝对路径，不要仅移动历史结果后假定能够直接续跑；保留原位置或通过现有续跑校验后再继续。

算法和参数详情见 `new/README.md`、`ABLATION.md`、`SENSITIVITY.md`、`ENTROPIC_BASELINE.md`、`RESUME.md`。计时脚本的临时中间产物自动清理，不归档结果。

## 检查

```bash
python new/main.py --help
python new/run_baselines.py --help
python -m unittest discover -s new -p test_end_to_end_timing.py -v
```

测试代码一并保留；真实数据身份检查测试需先放入相应 XES 文件。源码清单对应整理时的快照，后续修改代码需重新记录哈希。
