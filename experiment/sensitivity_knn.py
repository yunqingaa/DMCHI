import inspect
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


import build_graph as graph_module
import model as model_module


# ===================== 实验配置 =====================
KNN_LIST = [3, 5, 8, 10, 15, 20, 25]
REPEAT_TIMES = 2

DATASETS: Dict[str, str] = {
    "Dataset1": "../data/BPI_Challenge_2012.xes",
    "Dataset2": "../data/BPI_Challenge_2013.xes",
    "Dataset3": "../data/BPI_Challenge_2017.xes",
    "Dataset4": "../data/BPI_Challenge_2019.xes",
    "Dataset5": "../data/Hospital Billing.xes",
    "Dataset6": "../data/PermitLog.xes",
}

RESULT_DIR = "sensitivity/product"
FIGURE_DIR = "sensitivity/figures"
MODEL_RESULT_DIR = "sensitivity/result"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(MODEL_RESULT_DIR, exist_ok=True)


# ===================== 工具函数 =====================
def to_native_type(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.float32, np.float64)):
        return float(value)
    if isinstance(value, (np.int32, np.int64)):
        return int(value)
    return value


def refresh_global_vocabs(dataset_names: List[str]) -> None:
    """确保 build_graph 在参数敏感性实验前使用正确的数据集集合构建全局词表。"""
    if hasattr(graph_module, "DATASETS") and hasattr(graph_module, "build_global_vocabs"):
        graph_module.DATASETS = [{"name": name} for name in dataset_names]
        try:
            ngram_vocab, res_vocab = graph_module.build_global_vocabs()
            if hasattr(graph_module, "GLOBAL_NGRAM_VOCAB"):
                graph_module.GLOBAL_NGRAM_VOCAB = ngram_vocab
            if hasattr(graph_module, "GLOBAL_RES_VOCAB"):
                graph_module.GLOBAL_RES_VOCAB = res_vocab
            print(f"✅ refreshed global vocabs | ngram={len(ngram_vocab)} | resource={len(res_vocab)}")
        except Exception as exc:  # pragma: no cover
            print(f"⚠️ refresh_global_vocabs failed: {exc}")



def build_graph_with_knn(ds_name: str, k_n: int) -> None:
    """兼容两种 build_multi_view_graph 写法：显式参数 or 全局变量。"""
    if hasattr(graph_module, "KNN_NEIGHBORS"):
        graph_module.KNN_NEIGHBORS = k_n

    build_fn = graph_module.build_multi_view_graph
    sig = inspect.signature(build_fn)
    if "knn_neighbors" in sig.parameters:
        build_fn(ds_name, knn_neighbors=k_n)
    else:
        build_fn(ds_name)



def load_training_metrics(ds_name: str) -> Dict[str, float]:
    metric_path = os.path.join(MODEL_RESULT_DIR, f"cluster_result_{ds_name}.npz")
    if not os.path.exists(metric_path):
        raise FileNotFoundError(f"Training result not found: {metric_path}")

    data = np.load(metric_path, allow_pickle=True)
    return {
        "sil": float(data["silhouette"]),
        "db": float(data["db"]),
        "ch": float(data["ch"]),
        "csr": float(data["csr"]),
    }


# ===================== 单个数据集实验 =====================
def run_single_dataset(ds_name: str, xes_path: str = ""):
    print("\n" * 2)
    print("=" * 80)
    print(f"🚀 开始处理数据集：{ds_name}")
    print("=" * 80)

    result_save_path = os.path.join(RESULT_DIR, f"{ds_name}_knn_result.json")

    exp_result = {
        "dataset": ds_name,
        "config": {
            "KNN_LIST": KNN_LIST,
            "repeat": REPEAT_TIMES,
        },
        "quality": {},
    }

    for k_n in KNN_LIST:
        print(f"\n{'=' * 60}")
        print(f"📊 {ds_name} | k_n={k_n}")
        print(f"{'=' * 60}")

        sil_list, db_list, ch_list, csr_list = [], [], [], []

        for t in range(REPEAT_TIMES):
            print(f"\n🔁 第 {t + 1}/{REPEAT_TIMES} 次运行")

            build_graph_with_knn(ds_name, k_n)
            model_module.train_dataset(ds_name)
            metric_dict = load_training_metrics(ds_name)

            sil_list.append(metric_dict["sil"])
            db_list.append(metric_dict["db"])
            ch_list.append(metric_dict["ch"])
            csr_list.append(metric_dict["csr"])

        exp_result["quality"][str(k_n)] = {
            "sil_mean": to_native_type(np.mean(sil_list)),
            "sil_std": to_native_type(np.std(sil_list)),
            "db_mean": to_native_type(np.mean(db_list)),
            "db_std": to_native_type(np.std(db_list)),
            "ch_mean": to_native_type(np.mean(ch_list)),
            "ch_std": to_native_type(np.std(ch_list)),
            "csr_mean": to_native_type(np.mean(csr_list)),
            "csr_std": to_native_type(np.std(csr_list)),
        }

    with open(result_save_path, "w", encoding="utf-8") as f:
        json.dump(exp_result, f, indent=2, ensure_ascii=False)

    print(f"\n✅ {ds_name} 实验完成！保存至 {result_save_path}")
    return exp_result


# ===================== 可视化 =====================
def _load_metric_by_dataset(metric_key: str):
    """
    读取所有数据集在不同 k_n 下的某个指标。
    返回:
        dataset_curves: dict[ds_name] = {"k": [...], "mean": [...], "std": [...]}
    """
    dataset_curves = {}

    for ds_name in DATASETS.keys():
        json_path = os.path.join(RESULT_DIR, f"{ds_name}_knn_result.json")
        if not os.path.exists(json_path):
            print(f"⚠️ Skip {ds_name}: result not found")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        quality = data.get("quality", {})
        k_vals, mean_vals, std_vals = [], [], []

        for k in KNN_LIST:
            k_str = str(k)
            if k_str not in quality:
                continue

            mean_key = f"{metric_key}_mean"
            std_key = f"{metric_key}_std"

            if mean_key not in quality[k_str]:
                continue

            k_vals.append(k)
            mean_vals.append(float(quality[k_str][mean_key]))
            std_vals.append(float(quality[k_str].get(std_key, 0.0)))

        if len(k_vals) > 0:
            dataset_curves[ds_name] = {
                "k": k_vals,
                "mean": mean_vals,
                "std": std_vals,
            }

    return dataset_curves


def _compute_average_curve(dataset_curves):
    """
    对所有数据集的曲线按 k_n 求平均和标准差。
    """
    metric_by_k = {k: [] for k in KNN_LIST}

    for ds_name, curve in dataset_curves.items():
        for k, v in zip(curve["k"], curve["mean"]):
            metric_by_k[k].append(v)

    k_list, avg_vals, std_vals = [], [], []
    for k in KNN_LIST:
        vals = metric_by_k[k]
        if len(vals) == 0:
            continue
        k_list.append(k)
        avg_vals.append(float(np.mean(vals)))
        std_vals.append(float(np.std(vals)))

    return k_list, avg_vals, std_vals


def _plot_metric_with_background(
    metric_key: str,
    title: str,
    ylabel: str,
    higher_is_better: bool,
    save_name: str,
):
    dataset_curves = _load_metric_by_dataset(metric_key)
    if len(dataset_curves) == 0:
        print(f"⚠️ No valid data for metric: {metric_key}")
        return

    k_list, avg_vals, avg_std = _compute_average_curve(dataset_curves)
    if len(k_list) == 0:
        print(f"⚠️ No valid averaged points for metric: {metric_key}")
        return

    avg_arr = np.array(avg_vals)
    std_arr = np.array(avg_std)

    if higher_is_better:
        best_idx = int(np.argmax(avg_arr))
    else:
        best_idx = int(np.argmin(avg_arr))

    best_k = k_list[best_idx]
    best_val = avg_arr[best_idx]

    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    # 1) 各数据集淡色背景曲线
    dataset_handles = []
    dataset_labels = []
    for ds_name, curve in dataset_curves.items():
        line, = ax.plot(
            curve["k"],
            curve["mean"],
            marker="o",
            linewidth=1.2,
            alpha=0.22,
            label=ds_name
        )
        dataset_handles.append(line)
        dataset_labels.append(ds_name)

    # 2) 平均曲线
    avg_line, = ax.plot(
        k_list,
        avg_arr,
        marker="o",
        markersize=8,
        linewidth=2.8,
        label="Average across datasets"
    )

    # 3) 误差带
    ax.fill_between(
        k_list,
        avg_arr - std_arr,
        avg_arr + std_arr,
        alpha=0.18
    )

    # 4) 最佳点
    best_scatter = ax.scatter(
        [best_k],
        [best_val],
        marker="*",
        s=200,
        zorder=6,
        label="Best point"
    )

    ax.annotate(
        f"Best: $k_n$={best_k}\n{best_val:.4f}",
        xy=(best_k, best_val),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold"
    )

    ax.set_xlabel("Number of KNN Neighbors ($k_n$)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(k_list)

    # -----------------------------
    # 图例1：主图例，放到上方图外
    # -----------------------------
    legend_main = ax.legend(
        [avg_line, best_scatter],
        ["Average across datasets", "Best point"],
        loc="upper left",
        bbox_to_anchor=(1.02, 0.9),
        fontsize=10,
        frameon=True
    )
    ax.add_artist(legend_main)

    # -----------------------------
    # 图例2：数据集图例，放到右侧图外
    # -----------------------------
    legend_datasets = ax.legend(
        dataset_handles,
        dataset_labels,
        title="Datasets",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=9,
        title_fontsize=10,
        frameon=True,
        ncol=1
    )

    plt.tight_layout(rect=[0, 0, 0.8, 0.92])  # 给右侧数据集图例留空间
    png_path = os.path.join(FIGURE_DIR, save_name)
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Figure saved: {png_path}")


def visualize_all_datasets_academic() -> None:
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 12
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"

    # 1. 平均 Silhouette
    _plot_metric_with_background(
        metric_key="sil",
        title="KNN Sensitivity Analysis: Silhouette Score",
        ylabel="Silhouette",
        higher_is_better=True,
        save_name="average_silhouette_knn_with_background.png",
    )

    # 2. 平均 DB
    _plot_metric_with_background(
        metric_key="db",
        title="KNN Sensitivity Analysis: Davies--Bouldin Index",
        ylabel="DB",
        higher_is_better=False,
        save_name="average_db_knn_with_background.png",
    )

    # 3. 平均 CH
    _plot_metric_with_background(
        metric_key="ch",
        title="KNN Sensitivity Analysis: Calinski--Harabasz Index",
        ylabel="CH",
        higher_is_better=True,
        save_name="average_ch_knn_with_background.png",
    )

    # 4. 平均 CSR
    _plot_metric_with_background(
        metric_key="csr",
        title="KNN Sensitivity Analysis: Constraint Satisfaction Ratio",
        ylabel="CSR",
        higher_is_better=True,
        save_name="average_csr_knn_with_background.png",
    )

# ===================== 主函数 =====================
if __name__ == "__main__":
    # refresh_global_vocabs(list(DATASETS.keys()))
    #
    # for ds_name, xes_path in DATASETS.items():
    #     run_single_dataset(ds_name, xes_path)

    visualize_all_datasets_academic()
    print("\n🎉 全部实验 + 可视化完成！")
