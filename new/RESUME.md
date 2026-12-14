# 中断后续跑

更新服务器代码时请同步完整 `new/` 目录。若出现 `pipeline.resume_support` 属性不存在，说明入口与 `main.py` 版本不一致；新版入口直接加载续跑模块并幂等挂接种子检查点，避免漏过已完成结果。运行目录名必须与磁盘一致，例如 `run_027` 与 `run_27` 是两个不同路径。

在项目根目录执行。消融实验和敏感性实验分别恢复各自最近一次运行：

```bash
python -u new/ablation.py --resume
python -u new/sensitivity.py --resume
```

建议明确指定需要恢复的目录，避免选到其他试运行：

```bash
python -u new/ablation.py --resume experiment_runs/run_021
python -u new/sensitivity.py --resume experiment_runs/run_022
```

将示例编号替换为实际编号。`new/experiments.py --resume` 也可以恢复正式消融实验。

续跑自动读取原始配置，包括数据集、参数组合、随机种子和评价设置；不要同时传入 `--seeds` 等其他选项。继续使用原运行目录，不创建新的运行编号。已完成且通过校验的配置/种子会显示 `resume=completed (skipped)`，不重复评价。汇总表重新生成，原配置、已完成种子结果保持不变。

检查点粒度是一个参数配置下的一个随机种子。中断时尚未完成的种子从头执行，不能恢复到 PAM 迭代或流程评价内部。预处理产物完整时会复用；未完成的结果先移入 `resume_history/`，该目录也保存续跑前的汇总表、续跑代码快照和进度记录。

恢复会检查原始数据、配置、已保存输入和评价实现。旧版运行目录通过校验后也可恢复；不兼容时会报错，避免把不同实验混入同一结果。请保留完整运行目录（包括 `_work/`、`_inputs/`、`source/` 和根目录 JSON），不要只复制汇总 CSV。

先结束原进程，再启动续跑。同一目录不能同时运行两个进程。普通新运行仍使用原命令，不加 `--resume`。
