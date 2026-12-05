import gc
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
from model import train_dataset

# ===================== 核心配置 =====================
FIXED_PARAMS = {"kn": 5}
P_VALUES = [1, 2, 3, 4, 5, 6]
REPEAT_TIMES = 2

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

PRODUCT_DIR = "product"
RESULT_DIR = "result"
FIGURE_DIR = "figures"
os.makedirs(PRODUCT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

RESULT_JSON = os.path.join(RESULT_DIR, "sensitivity_p_6datasets_formal.json")


def _ensure_features_exist(ds_name: str, file_path: str) -> None:
    feature_path = os.path.join(PRODUCT_DIR, f"multi_view_features_{ds_name}.npz")
    if not os.path.exists(feature_path):
        print(f"📦 缺少特征文件，开始生成：{feature_path}")
        data.readfile(ds_name, file_path)


def _set_fixed_knn(kn: int) -> None:
    # build_graph.py 当前实现里使用全局 KNN_NEIGHBORS
    if hasattr(graph, "KNN_NEIGHBORS"):
        graph.KNN_NEIGHBORS = kn


def _read_cluster_metrics(ds_name: str) -> Dict[str, float]:
    result_path = os.path.join(RESULT_DIR, f"cluster_result_{ds_name}.npz")
    if not os.path.exists(result_path):
        raise FileNotFoundError(f"未找到聚类结果文件: {result_path}")

    arr = np.load(result_path, allow_pickle=True)
    return {
        "sil": float(arr["silhouette"].item()),
        "db": float(arr["db"].item()),
        "ch": float(arr["ch"].item()),
        "csr": float(arr["csr"].item()),
    }


def _to_native(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.float32, np.float64)):
        return float(v)
    if isinstance(v, (np.int32, np.int64)):
        return int(v)
    return v


# ===================== 多数据集敏感性实验 =====================
def run_p_sensitivity_all_datasets() -> Dict[str, Dict[str, Dict[str, float]]]:
    results: Dict[str, Dict[str, Dict[str, float]]] = {ds["name"]: {} for ds in DATASETS}

    print("=" * 80)
    print("📊 DMCHI 超实例质心数 p 参数敏感性实验（6数据集正式版）")
    print("=" * 80)

    _set_fixed_knn(FIXED_PARAMS["kn"])

    for dataset in DATASETS:
        ds_name = dataset["name"]
        file_path = dataset["path"]
        print(f"\n========== 正在处理数据集：{ds_name} ==========")

        _ensure_features_exist(ds_name, file_path)

        for p in P_VALUES:
            print(f"\n▶ {ds_name} | 运行 p = {p}")
            sil_list, db_list, ch_list, csr_list = [], [], [], []

            for t in range(REPEAT_TIMES):
                print(f"   🔁 Repeat {t + 1}/{REPEAT_TIMES}")

                # 1. 生成超实例（p 即最大质心数）
                hyper.run_centroid_pipeline(
                    ds_name,
                    file_path,
                    K=p,
                )

                # 2. 固定 kn=5 构图
                graph.build_multi_view_graph(ds_name=ds_name)

                # 3. 训练模型
                train_dataset(ds_name)

                # 4. 读取正式指标
                metrics = _read_cluster_metrics(ds_name)
                sil_list.append(metrics["sil"])
                db_list.append(metrics["db"])
                ch_list.append(metrics["ch"])
                csr_list.append(metrics["csr"])

                gc.collect()

            results[ds_name][str(p)] = {
                "sil_mean": _to_native(np.mean(sil_list)),
                "sil_std": _to_native(np.std(sil_list)),
                "db_mean": _to_native(np.mean(db_list)),
                "db_std": _to_native(np.std(db_list)),
                "ch_mean": _to_native(np.mean(ch_list)),
                "ch_std": _to_native(np.std(ch_list)),
                "csr_mean": _to_native(np.mean(csr_list)),
                "csr_std": _to_native(np.std(csr_list)),
            }

    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n💾 所有数据集结果已保存至：{RESULT_JSON}")
    return results


def _load_metric_by_dataset(results: Dict[str, Dict[str, Dict[str, float]]], metric_key: str):
    dataset_curves = {}
    for ds_name, p_dict in results.items():
        p_vals, mean_vals, std_vals = [], [], []
        for p in P_VALUES:
            if str(p) not in p_dict:
                continue
            p_vals.append(p)
            mean_vals.append(float(p_dict[str(p)][f"{metric_key}_mean"]))
            std_vals.append(float(p_dict[str(p)][f"{metric_key}_std"]))
        if p_vals:
            dataset_curves[ds_name] = {"p": p_vals, "mean": mean_vals, "std": std_vals}
    return dataset_curves


def _compute_average_curve(dataset_curves):
    metric_by_p = {p: [] for p in P_VALUES}
    for _, curve in dataset_curves.items():
        for p, v in zip(curve["p"], curve["mean"]):
            metric_by_p[p].append(v)

    p_list, avg_vals, avg_std = [], [], []
    for p in P_VALUES:
        vals = metric_by_p[p]
        if not vals:
            continue
        p_list.append(p)
        avg_vals.append(float(np.mean(vals)))
        avg_std.append(float(np.std(vals)))
    return p_list, avg_vals, avg_std


# ===================== 可视化（热力图 + 平均轮廓系数折线图） =====================
def plot_silhouette_heatmap(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    dataset_names = list(results.keys())
    heatmap_data = []

    for ds_name in dataset_names:
        row = []
        for p in P_VALUES:
            row.append(float(results[ds_name][str(p)]["sil_mean"]))
        heatmap_data.append(row)

    heatmap_data = np.array(heatmap_data)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    im = ax.imshow(heatmap_data, aspect="auto", cmap="Blues")

    ax.set_xlabel("Hyper-instance Centroid Number ($p$)", fontsize=12)
    ax.set_ylabel("Datasets", fontsize=12)
    ax.set_xticks(np.arange(len(P_VALUES)))
    ax.set_xticklabels(P_VALUES)
    ax.set_yticks(np.arange(len(dataset_names)))
    ax.set_yticklabels(dataset_names)

    for i in range(len(dataset_names)):
        for j in range(len(P_VALUES)):
            ax.text(
                j, i, f"{heatmap_data[i, j]:.3f}",
                ha="center", va="center", fontsize=9, color="black"
            )

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Silhouette", fontsize=11)

    plt.tight_layout()
    png_path = os.path.join(FIGURE_DIR, "silhouette_p_heatmap.png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Figure saved: {png_path}")


def plot_average_silhouette_curve(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    dataset_curves = _load_metric_by_dataset(results, "sil")
    if len(dataset_curves) == 0:
        print("⚠️ No valid data for silhouette")
        return

    p_list, avg_vals, avg_std = _compute_average_curve(dataset_curves)
    avg_arr = np.array(avg_vals)
    std_arr = np.array(avg_std)

    best_idx = int(np.argmax(avg_arr))
    best_p = p_list[best_idx]
    best_val = avg_arr[best_idx]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    ax.plot(
        p_list, avg_arr, marker="o", markersize=8, linewidth=2.8,
        label="Average Silhouette across datasets"
    )
    ax.fill_between(
        p_list, avg_arr - std_arr, avg_arr + std_arr,
        alpha=0.20, label="±1 std"
    )

    ax.scatter([best_p], [best_val], marker="*", s=220, zorder=6, label="Best point")
    ax.annotate(
        f"Best: $p$={best_p}\n{best_val:.4f}",
        xy=(best_p, best_val),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold"
    )

    ax.set_xlabel("Hyper-instance Centroid Number ($p$)", fontsize=12)
    ax.set_ylabel("Average Silhouette", fontsize=12)
    ax.set_xticks(p_list)
    ax.legend(loc="best", fontsize=10, frameon=True)

    plt.tight_layout()
    png_path = os.path.join(FIGURE_DIR, "average_silhouette_p_curve.png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Figure saved: {png_path}")


def plot_multi_dataset_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 12
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"

    plot_silhouette_heatmap(results)
    plot_average_silhouette_curve(results)


# ===================== 结果表格 =====================
def print_multi_table(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print("\n" + "=" * 120)
    print("📋 6数据集 p 参数敏感性实验结果表（正式指标）".center(120))
    print("=" * 120)

    metrics = ["sil_mean", "db_mean", "ch_mean", "csr_mean"]
    for metric in metrics:
        print(f"\n【指标：{metric}】")
        header = f"{'p':<6}"
        for ds_name in results.keys():
            header += f"{ds_name:<18}"
        print(header)
        print("-" * 120)

        for p in P_VALUES:
            row = f"{p:<6}"
            for ds_name in results.keys():
                val = results[ds_name][str(p)][metric]
                row += f"{val:<18.4f}"
            print(row)


if __name__ == "__main__":
    all_results = run_p_sensitivity_all_datasets()
    if os.path.exists(RESULT_JSON):
        with open(RESULT_JSON, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    print_multi_table(all_results)
    plot_multi_dataset_results(all_results)
    print("\n🎉 全部实验完成！")
