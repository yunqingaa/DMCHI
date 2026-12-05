import gc
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
import model as dmchi_model

# ===================== Experiment configuration =====================

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

# The selected structural parameters from the joint p-k_n sensitivity analysis.
DEFAULT_P = 5
DEFAULT_KN = 3

# Only gamma_2 is varied here.
GAMMA2_VALUES = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]

# Keep reconstruction and entropy weights consistent with the main experiment.
FIXED_GAMMA1 = 1.0
FIXED_GAMMA3 = 0.01

# Repetitions with different random seeds.
REPEAT_TIMES = 3
BASE_SEED = 42

REBUILD_DEFAULT_GRAPH_IF_RAW_EXISTS = True

PRODUCT_DIR = Path("product")
RESULT_DIR = Path("result") / "gamma2_sensitivity"
FIGURE_DIR = Path("figures") / "gamma2_sensitivity"
for d in [PRODUCT_DIR, RESULT_DIR, FIGURE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_CSV = RESULT_DIR / "gamma2_sensitivity_raw.csv"
SUMMARY_CSV = RESULT_DIR / "gamma2_sensitivity_summary.csv"
AVG_CSV = RESULT_DIR / "gamma2_sensitivity_average.csv"
NESTED_JSON = RESULT_DIR / "gamma2_sensitivity_nested.json"


# ===================== Utility functions =====================

def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for one repeat."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _safe_item(arr: np.lib.npyio.NpzFile, key: str, default: float = np.nan) -> float:
    if key not in arr.files:
        return float(default)
    value = arr[key]
    try:
        return float(value.item())
    except Exception:
        return float(value)


def _graph_path(ds_name: str) -> Path:
    return PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz"


def _feature_path(ds_name: str) -> Path:
    return PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"


def ensure_features_exist(ds_name: str, raw_path: str) -> None:
    """Generate multi-view features if they do not exist."""
    if _feature_path(ds_name).exists():
        return

    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Feature file is missing and raw XES is unavailable: {raw_path}"
        )

    print(f"📦 Generate features for {ds_name}: {_feature_path(ds_name)}")
    data.readfile(ds_name, raw_path)


def refresh_graph_vocabs() -> None:
    """Refresh build_graph global vocabularies after regenerating centroid traces."""
    if hasattr(graph, "build_global_vocabs"):
        graph.GLOBAL_NGRAM_VOCAB, graph.GLOBAL_RES_VOCAB = graph.build_global_vocabs()
        print(
            f"🔄 Refreshed graph vocabs | ngrams={len(graph.GLOBAL_NGRAM_VOCAB)}, "
            f"resources={len(graph.GLOBAL_RES_VOCAB)}"
        )


def ensure_default_graph(ds_name: str, raw_path: str) -> None:
    """Ensure the graph is built with p=DEFAULT_P and k_n=DEFAULT_KN.

    If raw data exists and REBUILD_DEFAULT_GRAPH_IF_RAW_EXISTS=True, rebuild to avoid
    accidentally using a graph from a previous p/k_n experiment. If raw data does not
    exist, use the existing graph file if present.
    """
    graph_file = _graph_path(ds_name)
    raw_exists = os.path.exists(raw_path)

    if not raw_exists:
        if graph_file.exists():
            print(
                f"⚠️ Raw XES unavailable for {ds_name}; using existing graph file: {graph_file}"
            )
            return
        raise FileNotFoundError(
            f"Neither raw XES nor graph file exists for {ds_name}: {raw_path}, {graph_file}"
        )

    if not REBUILD_DEFAULT_GRAPH_IF_RAW_EXISTS and graph_file.exists():
        print(f"✅ Use existing graph for {ds_name}: {graph_file}")
        return

    print(
        f"\n🧱 Rebuild default graph for {ds_name} | p={DEFAULT_P}, k_n={DEFAULT_KN}"
    )

    ensure_features_exist(ds_name, raw_path)

    hyper.run_centroid_pipeline(
        dataset_name=ds_name,
        RAW_XES_PATH=raw_path,
        K=DEFAULT_P,
    )

    # Set KNN neighborhood size for graph construction.
    if hasattr(graph, "KNN_NEIGHBORS"):
        graph.KNN_NEIGHBORS = DEFAULT_KN

    refresh_graph_vocabs()
    graph.build_multi_view_graph(ds_name)


def compute_final_pairwise_rates(ds_name: str, cluster_pred: np.ndarray) -> Dict[str, float]:
    """Compute final KMeans ML/CL rates from saved graph constraints."""
    graph_file = _graph_path(ds_name)
    if not graph_file.exists():
        return {"ml_rate": np.nan, "cl_rate": np.nan, "num_ml": 0, "num_cl": 0}

    g = np.load(graph_file, allow_pickle=True)
    ml = g["must_link_pairs"] if "must_link_pairs" in g.files else np.empty((0, 2), dtype=np.int64)
    cl = g["cannot_link_pairs"] if "cannot_link_pairs" in g.files else np.empty((0, 2), dtype=np.int64)

    if hasattr(dmchi_model, "compute_must_link_rate"):
        ml_rate = dmchi_model.compute_must_link_rate(cluster_pred, ml)
    else:
        ml_rate = np.nan

    if hasattr(dmchi_model, "compute_cannot_link_rate"):
        cl_rate = dmchi_model.compute_cannot_link_rate(cluster_pred, cl)
    else:
        cl_rate = np.nan

    return {
        "ml_rate": float(ml_rate),
        "cl_rate": float(cl_rate),
        "num_ml": int(len(ml)),
        "num_cl": int(len(cl)),
    }


def read_latest_metrics(ds_name: str) -> Dict[str, float]:
    """Read metrics saved by model.train_dataset."""
    result_path = Path("result") / f"cluster_result_{ds_name}.npz"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing training result: {result_path}")

    arr = np.load(result_path, allow_pickle=True)
    cluster_pred = arr["cluster_pred"]
    final_rates = compute_final_pairwise_rates(ds_name, cluster_pred)

    return {
        "silhouette": _safe_item(arr, "silhouette"),
        "ch": _safe_item(arr, "ch"),
        "db": _safe_item(arr, "db"),
        "csr": _safe_item(arr, "csr"),
        # q-based rates are produced by the existing model.py implementation.
        "csr_q": _safe_item(arr, "csr_q"),
        "ml_rate_q": _safe_item(arr, "ml_rate_q"),
        "cl_rate_q": _safe_item(arr, "cl_rate_q"),
        **final_rates,
    }


def copy_latest_result(ds_name: str, gamma2: float, repeat_id: int) -> None:
    """Archive model.py's overwritten cluster_result file for traceability."""
    src = Path("result") / f"cluster_result_{ds_name}.npz"
    if not src.exists():
        return
    dst_dir = RESULT_DIR / "cluster_outputs"
    dst_dir.mkdir(parents=True, exist_ok=True)
    gamma_tag = str(gamma2).replace(".", "p")
    dst = dst_dir / f"cluster_result_{ds_name}_g2_{gamma_tag}_r{repeat_id}.npz"
    shutil.copy2(src, dst)


def run_one_training(ds_name: str, gamma2: float, repeat_id: int) -> Dict[str, float]:
    """Set gamma2 in model.py, run training, then collect metrics."""
    seed = BASE_SEED + repeat_id
    set_seed(seed)

    dmchi_model.GAMMA1 = FIXED_GAMMA1
    dmchi_model.GAMMA2 = gamma2
    dmchi_model.GAMMA3 = FIXED_GAMMA3

    print(
        f"\n🚀 Train {ds_name} | gamma2={gamma2} | repeat={repeat_id + 1}/{REPEAT_TIMES} | seed={seed}"
    )
    dmchi_model.train_dataset(ds_name)

    metrics = read_latest_metrics(ds_name)
    copy_latest_result(ds_name, gamma2, repeat_id)

    # Clean up GPU/CPU memory between runs.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


# ===================== Experiment runner =====================

def run_gamma2_sensitivity() -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    print("=" * 90)
    print("📊 DMCHI gamma_2 sensitivity experiment")
    print(f"Fixed structural parameters: p={DEFAULT_P}, k_n={DEFAULT_KN}")
    print(f"Gamma2 values: {GAMMA2_VALUES}")
    print("=" * 90)

    for ds in DATASETS:
        ds_name = ds["name"]
        raw_path = ds["path"]

        print(f"\n{'=' * 30} {ds_name} {'=' * 30}")
        ensure_default_graph(ds_name, raw_path)

        for gamma2 in GAMMA2_VALUES:
            for repeat_id in range(REPEAT_TIMES):
                metrics = run_one_training(ds_name, gamma2, repeat_id)
                row = {
                    "dataset": ds_name,
                    "gamma2": float(gamma2),
                    "repeat": int(repeat_id),
                    "seed": int(BASE_SEED + repeat_id),
                    "fixed_p": int(DEFAULT_P),
                    "fixed_kn": int(DEFAULT_KN),
                    **metrics,
                }
                rows.append(row)

                pd.DataFrame(rows).to_csv(RAW_CSV, index=False)

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RAW_CSV, index=False)
    print(f"\n✅ Saved raw results: {RAW_CSV}")
    return raw_df


def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "silhouette",
        "db",
        "ch",
        "csr",
        "ml_rate",
        "cl_rate",
        "csr_q",
        "ml_rate_q",
        "cl_rate_q",
    ]

    agg_spec = {}
    for m in metrics:
        if m in raw_df.columns:
            agg_spec[m] = ["mean", "std"]

    summary = raw_df.groupby(["dataset", "gamma2"]).agg(agg_spec)
    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"✅ Saved dataset-level summary: {SUMMARY_CSV}")

    average = raw_df.groupby("gamma2").agg(agg_spec)
    average.columns = [f"{m}_{stat}" for m, stat in average.columns]
    average = average.reset_index()
    average.to_csv(AVG_CSV, index=False)
    print(f"✅ Saved average summary: {AVG_CSV}")

    nested = {}
    for _, row in average.iterrows():
        g = str(row["gamma2"])
        nested[g] = {k: float(v) for k, v in row.items() if k != "gamma2"}
    with open(NESTED_JSON, "w", encoding="utf-8") as f:
        json.dump(nested, f, indent=2)
    print(f"✅ Saved nested JSON: {NESTED_JSON}")

    return average


# ===================== Plotting =====================

def _plot_metric_line(
    ax,
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    higher_is_better: bool = True,
) -> None:
    x = df["gamma2"].to_numpy(dtype=float)
    y = df[f"{metric}_mean"].to_numpy(dtype=float)
    y_std = df.get(f"{metric}_std", pd.Series(np.zeros_like(y))).to_numpy(dtype=float)

    ax.plot(x, y, marker="o")
    ax.fill_between(x, y - y_std, y + y_std, alpha=0.15)
    ax.set_xlabel(r"Constraint weight $\gamma_2$")
    ax.set_ylabel(ylabel)
    suffix = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(f"{ylabel} ({suffix})")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)


def plot_average_curves(avg_df: pd.DataFrame) -> None:
    """Create paper-friendly average sensitivity curves."""
    plt.rcParams["font.family"] = "Times New Roman"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    _plot_metric_line(axes[0], avg_df, "silhouette", "Silhouette", True)
    _plot_metric_line(axes[1], avg_df, "csr", "CSR", True)
    fig.suptitle(r"Sensitivity to the constraint weight $\gamma_2$", y=1.03)
    plt.tight_layout()
    out = FIGURE_DIR / "avg_gamma2_silhouette_csr.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved figure: {out}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    _plot_metric_line(axes[0], avg_df, "ml_rate", "ML-rate", True)
    _plot_metric_line(axes[1], avg_df, "cl_rate", "CL-rate", True)
    fig.suptitle(r"Pairwise rule satisfaction under different $\gamma_2$", y=1.03)
    plt.tight_layout()
    out = FIGURE_DIR / "avg_gamma2_ml_cl_rates.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved figure: {out}")

    # Optional extended figure for all internal clustering metrics.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    _plot_metric_line(axes[0], avg_df, "silhouette", "Silhouette", True)
    _plot_metric_line(axes[1], avg_df, "db", "Davies-Bouldin", False)
    _plot_metric_line(axes[2], avg_df, "ch", "Calinski-Harabasz", True)
    fig.suptitle(r"Clustering metrics under different $\gamma_2$", y=1.03)
    plt.tight_layout()
    out = FIGURE_DIR / "avg_gamma2_clustering_metrics.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved figure: {out}")


def plot_dataset_heatmap(summary_df: pd.DataFrame, metric: str = "csr_mean") -> None:
    """Create dataset-by-gamma2 heatmap for a selected metric."""
    if metric not in summary_df.columns:
        return

    pivot = summary_df.pivot(index="dataset", columns="gamma2", values=metric)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(r"Constraint weight $\gamma_2$")
    ax.set_ylabel("Dataset")
    ax.set_title(metric.replace("_", " "))
    fig.colorbar(im, ax=ax)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)

    plt.tight_layout()
    out = FIGURE_DIR / f"dataset_gamma2_{metric}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved figure: {out}")


def make_plots(avg_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    plot_average_curves(avg_df)
    plot_dataset_heatmap(summary_df, "silhouette_mean")
    plot_dataset_heatmap(summary_df, "csr_mean")


# ===================== Main =====================

if __name__ == "__main__":
    raw = run_gamma2_sensitivity()
    avg = summarize_results(raw)
    summary = pd.read_csv(SUMMARY_CSV)
    make_plots(avg, summary)
    print("\n🎉 Gamma2 sensitivity experiment completed.")
