import os
import json
import numpy as np
from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.obj import EventLog

# ===================== 配置项 =====================
# 支持单个文件 / 多个文件批量统计
DATASET_PATHS = {
    "BPI_Challenge_2012": "../data/BPI_Challenge_2012.xes",
    "BPI_Challenge_2013": "../data/BPI_Challenge_2013.xes",
    "BPI_Challenge_2017": "../data/BPI_Challenge_2017.xes",
    "BPI_Challenge_2019": "../data/BPI_Challenge_2019.xes",
    "BPI_Challenge_2020": "../data/PermitLog.xes",
    "BPI_Challenge_2021": "../data/Hospital Billing.xes",
}
SAVE_PATH = "result/dataset_statistics.json"


# ===================== 核心统计函数 =====================
def calculate_log_statistics(log_path: str) -> dict:
    if not os.path.exists(log_path):
        return {"error": "文件不存在"}
    log: EventLog = xes_importer.apply(log_path)
    if len(log) == 0:
        return {"error": "日志为空"}

    # 轨迹基础统计
    trace_lengths = [len(trace) for trace in log]
    total_instances = len(log)
    total_events = sum(trace_lengths)
    avg_trace_len = round(np.mean(trace_lengths), 2)

    # 活动类型统计
    activities = []
    # 新增：资源统计 (org:resource)
    resources = []
    for trace in log:
        for event in trace:
            activities.append(event.get("concept:name", "unknown"))
            resources.append(event.get("org:resource", "unknown"))

    unique_activities = len(set(activities))
    unique_resources = len(set(resources))  # 唯一资源数量

    # 精简指标：删除最小/最大/标准差
    return {
        "流程实例数": total_instances,
        "总事件数": total_events,
        "唯一活动类型数": unique_activities,
        "唯一资源数": unique_resources,
        "平均轨迹长度": avg_trace_len
    }


# ===================== 纯Python格式化表格 =====================
def print_table(stats_dict):
    # 精简表头
    header = f"{'数据集名称':<15} {'实例数':<10} {'总事件数':<10} {'活动数':<10} {'资源数':<10} {'平均轨迹长度':<12}"
    print("=" * 100)
    print("📊 流程数据集基础统计信息")
    print("=" * 100)
    print(header)
    print("-" * 100)

    for name, stats in stats_dict.items():
        if "error" in stats:
            print(f"{name:<15} ❌文件不存在")
            continue
        row = (
            f"{name:<15} {stats['流程实例数']:<10} {stats['总事件数']:<10} "
            f"{stats['唯一活动类型数']:<10} {stats['唯一资源数']:<10} {stats['平均轨迹长度']:<12}"
        )
        print(row)
    print("=" * 100)


# ===================== 主函数 =====================
if __name__ == "__main__":
    all_stats = {}
    os.makedirs("result", exist_ok=True)

    for name, path in DATASET_PATHS.items():
        all_stats[name] = calculate_log_statistics(path)

    # 打印表格
    print_table(all_stats)

    # 保存结果
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 统计结果已保存至：{SAVE_PATH}")