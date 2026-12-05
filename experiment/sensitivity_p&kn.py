"""
DMCHI joint sensitivity experiment for hyper-instance centroid number p and KNN size k_n.

Direct replacement for the previous sensitivity_p&kn.py.

Main improvements:
1. Rebuilds graph vocabularies after each hyper-instance generation, avoiding stale vocabularies.
2. Uses p-k joint grid, including k_n=8 by default.
3. Saves raw repeated results and summary results to CSV/JSON.
4. Records Silhouette, DB, CH, CSR, ML/CL rates, communication statistics, and graph statistics.
5. Uses fixed random seeds for repeat runs.
6. Generates paper-friendly heatmaps instead of 3D surfaces.

Run order inside this script:
getdata.py -> Hyper_Instance.py -> build_graph.py -> model.py
"""

import csv
import gc
import json
import os
import random
import shutil
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
from model import (
    train_dataset,
    compute_must_link_rate,
    compute_cannot_link_rate,
    compute_constraint_satisfaction_rate,
)

# ===================== Core configuration =====================
# p: maximum number of centroids in each hyper-instance
P_VALUES = [1, 2, 3, 4, 5, 6]

# k_n: KNN neighborhood size for multi-view graph construction
# Include 8 because preliminary runs suggested it may interact with p.
K_VALUES = [3, 5, 8, 10, 15]

# Recommended: >=3 for paper results; 5 is better if runtime permits.
REPEAT_TIMES = 3
BASE_SEED = 42

# If True, remove previous sensitivity outputs and rerun all combinations.
# If False, completed dataset-p-k combinations in the summary CSV will be skipped.
OVERWRITE_RESULTS = False

# Whether to save a copy of each cluster_result_*.npz for each repeat.
# This can consume much disk space because embeddings are stored.
SAVE_EACH_CLUSTER_NPZ = False

# Dataset configuration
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
RUN_COPY_DIR = os.path.join(RESULT_DIR, "pk_cluster_npz")

os.makedirs(PRODUCT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(RUN_COPY_DIR, exist_ok=True)

RAW_CSV = os.path.join(RESULT_DIR, "sensitivity_pk_raw.csv")
SUMMARY_CSV = os.path.join(RESULT_DIR, "sensitivity_pk_summary.csv")
AVG_SUMMARY_CSV = os.path.join(RESULT_DIR, "sensitivity_pk_average_summary.csv")
NESTED_JSON = os.path.join(RESULT_DIR, "sensitivity_pk_nested.json")
CONFIG_JSON = os.path.join(RESULT_DIR, "sensitivity_pk_config.json")

RAW_FIELDS = [
    "dataset", "p", "k", "repeat", "seed",
    "sil", "db", "ch", "csr", "ml_rate", "cl_rate",
    "csr_q", "ml_rate_q", "cl_rate_q",
    "num_raw_valid", "num_hyper_instances", "upload_hyper",
    "avg_centroids_per_hyper", "compression_hyper_percent",
    "num_nodes", "must_link_count", "cannot_link_count",
]

SUMMARY_FIELDS = [
    "dataset", "p", "k", "repeat_times",
    "sil_mean", "sil_std",
    "db_mean", "db_std",
    "ch_mean", "ch_std",
    "csr_mean", "csr_std",
    "ml_rate_mean", "ml_rate_std",
    "cl_rate_mean", "cl_rate_std",
    "csr_q_mean", "csr_q_std",
    "ml_rate_q_mean", "ml_rate_q_std",
    "cl_rate_q_mean", "cl_rate_q_std",
    "num_raw_valid", "num_hyper_instances", "upload_hyper",
    "avg_centroids_per_hyper", "compression_hyper_percent",
    "num_nodes", "must_link_count", "cannot_link_count",
]


def set_seed(seed: int) -> None:
    """Set seeds for reproducible repeated training runs."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def cleanup_memory() -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_features_exist(ds_name: str, file_path: str) -> None:
    """Generate multi_view_features_*.npz if missing."""
    feature_path = os.path.join(PRODUCT_DIR, f"multi_view_features_{ds_name}.npz")
    if not os.path.exists(feature_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Raw XES file not found: {file_path}")
        print(f"📦 Missing feature file, generating: {feature_path}")
        data.readfile(ds_name, file_path)


def refresh_graph_vocabs_for_dataset(ds_name: str) -> Tuple[int, int]:
    """
    Rebuild graph.GLOBAL_NGRAM_VOCAB and graph.GLOBAL_RES_VOCAB using the current
    centroid_traces_{ds_name}.xes only.

    This avoids stale vocabularies caused by importing build_graph before regenerating
    centroid traces for the current p value.
    """
    xes_file = os.path.join(PRODUCT_DIR, f"centroid_traces_{ds_name}.xes")
    if not os.path.exists(xes_file):
        raise FileNotFoundError(f"Centroid XES file not found: {xes_file}")

    log = graph.xes_importer.apply(xes_file)
    all_ngrams = set()
    all_resources = set()

    ngram_min, ngram_max = getattr(graph, "NGRAM_RANGE", (1, 3))

    for trace in log:
        acts = [str(e["concept:name"]) for e in trace if "concept:name" in e]
        for n in range(ngram_min, ngram_max + 1):
            for i in range(len(acts) - n + 1):
                all_ngrams.add(tuple(acts[i:i + n]))
        for e in trace:
            if "org:resource" in e:
                all_resources.add(str(e["org:resource"]))

    graph.GLOBAL_NGRAM_VOCAB = sorted(all_ngrams)
    graph.GLOBAL_RES_VOCAB = sorted(all_resources)

    print(
        f"🔄 Refreshed graph vocab for {ds_name}: "
        f"n-grams={len(graph.GLOBAL_NGRAM_VOCAB)}, resources={len(graph.GLOBAL_RES_VOCAB)}"
    )
    return len(graph.GLOBAL_NGRAM_VOCAB), len(graph.GLOBAL_RES_VOCAB)


def compute_comm_stats(ds_name: str) -> Dict[str, float]:
    """Compute communication-related statistics for the current p setting."""
    feature_path = os.path.join(PRODUCT_DIR, f"multi_view_features_{ds_name}.npz")
    centroid_json_path = os.path.join(PRODUCT_DIR, f"centroids_result_{ds_name}.json")

    num_raw_valid = 0
    if os.path.exists(feature_path):
        feature_data = np.load(feature_path, allow_pickle=True)
        if "real_ids" in feature_data.files:
            num_raw_valid = int(len(feature_data["real_ids"]))

    num_hyper_instances = 0
    upload_hyper = 0
    if os.path.exists(centroid_json_path):
        with open(centroid_json_path, "r", encoding="utf-8") as f:
            centroids = json.load(f)
        num_hyper_instances = int(len(centroids))
        upload_hyper = int(sum(len(v) for v in centroids.values()))

    avg_centroids = float(upload_hyper / num_hyper_instances) if num_hyper_instances > 0 else 0.0
    compression = float(upload_hyper / num_raw_valid * 100.0) if num_raw_valid > 0 else 0.0

    return {
        "num_raw_valid": num_raw_valid,
        "num_hyper_instances": num_hyper_instances,
        "upload_hyper": upload_hyper,
        "avg_centroids_per_hyper": avg_centroids,
        "compression_hyper_percent": compression,
    }


def compute_graph_stats(ds_name: str) -> Dict[str, int]:
    """Read graph statistics after build_multi_view_graph."""
    graph_path = os.path.join(PRODUCT_DIR, f"multi_view_graph_{ds_name}.npz")
    if not os.path.exists(graph_path):
        return {"num_nodes": 0, "must_link_count": 0, "cannot_link_count": 0}

    arr = np.load(graph_path, allow_pickle=True)
    num_nodes = int(arr["cf_feat"].shape[0]) if "cf_feat" in arr.files else 0
    must_link_count = int(len(arr["must_link_pairs"])) if "must_link_pairs" in arr.files else 0
    cannot_link_count = int(len(arr["cannot_link_pairs"])) if "cannot_link_pairs" in arr.files else 0

    return {
        "num_nodes": num_nodes,
        "must_link_count": must_link_count,
        "cannot_link_count": cannot_link_count,
    }


def read_cluster_metrics(ds_name: str) -> Dict[str, float]:
    """Read the cluster_result_*.npz produced by model.train_dataset."""
    result_path = os.path.join(RESULT_DIR, f"cluster_result_{ds_name}.npz")
    if not os.path.exists(result_path):
        raise FileNotFoundError(f"Cluster result file not found: {result_path}")

    arr = np.load(result_path, allow_pickle=True)
    out = {
        "sil": float(np.asarray(arr["silhouette"]).item()),
        "db": float(np.asarray(arr["db"]).item()),
        "ch": float(np.asarray(arr["ch"]).item()),
        "csr": float(np.asarray(arr["csr"]).item()),
        "csr_q": float(np.asarray(arr["csr_q"]).item()) if "csr_q" in arr.files else np.nan,
        "ml_rate_q": float(np.asarray(arr["ml_rate_q"]).item()) if "ml_rate_q" in arr.files else np.nan,
        "cl_rate_q": float(np.asarray(arr["cl_rate_q"]).item()) if "cl_rate_q" in arr.files else np.nan,
        "ml_rate": np.nan,
        "cl_rate": np.nan,
    }

    # Compute final KMeans ML/CL rates if cluster_pred and graph constraints exist.
    graph_path = os.path.join(PRODUCT_DIR, f"multi_view_graph_{ds_name}.npz")
    if "cluster_pred" in arr.files and os.path.exists(graph_path):
        graph_arr = np.load(graph_path, allow_pickle=True)
        cluster_pred = arr["cluster_pred"]
        must_link_pairs = graph_arr["must_link_pairs"] if "must_link_pairs" in graph_arr.files else np.empty((0, 2), dtype=np.int64)
        cannot_link_pairs = graph_arr["cannot_link_pairs"] if "cannot_link_pairs" in graph_arr.files else np.empty((0, 2), dtype=np.int64)
        out["ml_rate"] = float(compute_must_link_rate(cluster_pred, must_link_pairs))
        out["cl_rate"] = float(compute_cannot_link_rate(cluster_pred, cannot_link_pairs))
        # Recompute CSR as a safety check; keep saved CSR if equivalent.
        out["csr"] = float(compute_constraint_satisfaction_rate(cluster_pred, must_link_pairs, cannot_link_pairs))

    return out


def append_csv_row(path: str, fieldnames: List[str], row: Dict[str, object]) -> None:
    """Append one row to CSV and create header if needed."""
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        safe_row = {k: row.get(k, "") for k in fieldnames}
        writer.writerow(safe_row)


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def completed_summary_keys() -> set:
    """Return completed (dataset, p, k) keys from summary CSV."""
    keys = set()
    for row in read_csv_rows(SUMMARY_CSV):
        try:
            keys.add((row["dataset"], int(row["p"]), int(row["k"])))
        except Exception:
            continue
    return keys


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    arr = np.array(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr))


def save_config() -> None:
    cfg = {
        "P_VALUES": P_VALUES,
        "K_VALUES": K_VALUES,
        "REPEAT_TIMES": REPEAT_TIMES,
        "BASE_SEED": BASE_SEED,
        "OVERWRITE_RESULTS": OVERWRITE_RESULTS,
        "DATASETS": DATASETS,
    }
    with open(CONFIG_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def maybe_reset_outputs() -> None:
    if not OVERWRITE_RESULTS:
        return
    for path in [RAW_CSV, SUMMARY_CSV, AVG_SUMMARY_CSV, NESTED_JSON, CONFIG_JSON]:
        if os.path.exists(path):
            os.remove(path)
    if os.path.exists(RUN_COPY_DIR):
        shutil.rmtree(RUN_COPY_DIR)
    os.makedirs(RUN_COPY_DIR, exist_ok=True)


def run_pk_sensitivity_all_datasets() -> None:
    """Run full p-k joint sensitivity experiment."""
    maybe_reset_outputs()
    save_config()

    done_keys = completed_summary_keys()

    print("=" * 90)
    print("📊 DMCHI joint sensitivity experiment: p × k_n")
    print(f"P_VALUES={P_VALUES}")
    print(f"K_VALUES={K_VALUES}")
    print(f"REPEAT_TIMES={REPEAT_TIMES}")
    print("=" * 90)

    for dataset in DATASETS:
        ds_name = dataset["name"]
        file_path = dataset["path"]

        print(f"\n{'=' * 30} {ds_name} {'=' * 30}")
        if not os.path.exists(file_path):
            print(f"⚠️ Skip {ds_name}: raw file not found: {file_path}")
            continue

        ensure_features_exist(ds_name, file_path)

        for p in P_VALUES:
            print(f"\n🧩 {ds_name} | Generate hyper-instances with p={p}")

            # Hyper-instance generation depends on p, but not on k_n.
            hyper.run_centroid_pipeline(
                dataset_name=ds_name,
                RAW_XES_PATH=file_path,
                K=p,
            )
            comm_stats = compute_comm_stats(ds_name)

            # Rebuild vocab after the current centroid traces are generated.
            refresh_graph_vocabs_for_dataset(ds_name)

            for k in K_VALUES:
                key_tuple = (ds_name, int(p), int(k))
                if key_tuple in done_keys:
                    print(f"⏭️ Skip completed combination: {ds_name} | p={p}, k={k}")
                    continue

                print(f"\n▶ {ds_name} | p={p}, k_n={k}")

                # Graph construction depends on k_n.
                graph.KNN_NEIGHBORS = int(k)
                graph.build_multi_view_graph(ds_name)
                graph_stats = compute_graph_stats(ds_name)

                repeat_metrics: List[Dict[str, float]] = []

                for repeat in range(REPEAT_TIMES):
                    seed = BASE_SEED + repeat
                    print(f"\n   🔁 Repeat {repeat + 1}/{REPEAT_TIMES} | seed={seed}")
                    set_seed(seed)

                    train_dataset(ds_name)
                    metrics = read_cluster_metrics(ds_name)
                    repeat_metrics.append(metrics)

                    raw_row = {
                        "dataset": ds_name,
                        "p": int(p),
                        "k": int(k),
                        "repeat": int(repeat),
                        "seed": int(seed),
                        **metrics,
                        **comm_stats,
                        **graph_stats,
                    }
                    append_csv_row(RAW_CSV, RAW_FIELDS, raw_row)

                    if SAVE_EACH_CLUSTER_NPZ:
                        src = os.path.join(RESULT_DIR, f"cluster_result_{ds_name}.npz")
                        dst = os.path.join(RUN_COPY_DIR, f"cluster_result_{ds_name}_p{p}_k{k}_r{repeat}.npz")
                        if os.path.exists(src):
                            shutil.copy2(src, dst)

                    cleanup_memory()

                # Summary over repeated training seeds.
                sil_mean, sil_std = mean_std(m["sil"] for m in repeat_metrics)
                db_mean, db_std = mean_std(m["db"] for m in repeat_metrics)
                ch_mean, ch_std = mean_std(m["ch"] for m in repeat_metrics)
                csr_mean, csr_std = mean_std(m["csr"] for m in repeat_metrics)
                ml_mean, ml_std = mean_std(m["ml_rate"] for m in repeat_metrics)
                cl_mean, cl_std = mean_std(m["cl_rate"] for m in repeat_metrics)
                csr_q_mean, csr_q_std = mean_std(m["csr_q"] for m in repeat_metrics)
                ml_q_mean, ml_q_std = mean_std(m["ml_rate_q"] for m in repeat_metrics)
                cl_q_mean, cl_q_std = mean_std(m["cl_rate_q"] for m in repeat_metrics)

                summary_row = {
                    "dataset": ds_name,
                    "p": int(p),
                    "k": int(k),
                    "repeat_times": int(REPEAT_TIMES),
                    "sil_mean": sil_mean,
                    "sil_std": sil_std,
                    "db_mean": db_mean,
                    "db_std": db_std,
                    "ch_mean": ch_mean,
                    "ch_std": ch_std,
                    "csr_mean": csr_mean,
                    "csr_std": csr_std,
                    "ml_rate_mean": ml_mean,
                    "ml_rate_std": ml_std,
                    "cl_rate_mean": cl_mean,
                    "cl_rate_std": cl_std,
                    "csr_q_mean": csr_q_mean,
                    "csr_q_std": csr_q_std,
                    "ml_rate_q_mean": ml_q_mean,
                    "ml_rate_q_std": ml_q_std,
                    "cl_rate_q_mean": cl_q_mean,
                    "cl_rate_q_std": cl_q_std,
                    **comm_stats,
                    **graph_stats,
                }
                append_csv_row(SUMMARY_CSV, SUMMARY_FIELDS, summary_row)

                print(
                    f"✅ Summary | {ds_name} p={p}, k={k}: "
                    f"Sil={sil_mean:.4f}±{sil_std:.4f}, "
                    f"DB={db_mean:.4f}±{db_std:.4f}, "
                    f"CH={ch_mean:.4f}±{ch_std:.4f}, "
                    f"CSR={csr_mean:.4f}±{csr_std:.4f}"
                )

    build_average_summary()
    export_nested_json()
    plot_all_heatmaps()
    print("\n🎉 All p × k_n sensitivity experiments finished.")


def build_average_summary() -> None:
    """Average summary metrics over datasets for each p-k combination."""
    rows = read_csv_rows(SUMMARY_CSV)
    if not rows:
        print("⚠️ No summary rows found; skip average summary.")
        return

    grouped: Dict[Tuple[int, int], List[Dict[str, str]]] = {}
    for row in rows:
        key = (int(row["p"]), int(row["k"]))
        grouped.setdefault(key, []).append(row)

    fields = [
        "p", "k", "dataset_count",
        "sil_mean_avg", "sil_mean_std_across_datasets",
        "db_mean_avg", "db_mean_std_across_datasets",
        "ch_mean_avg", "ch_mean_std_across_datasets",
        "csr_mean_avg", "csr_mean_std_across_datasets",
        "ml_rate_mean_avg", "cl_rate_mean_avg",
        "upload_hyper_avg", "compression_hyper_percent_avg",
        "balanced_score",
    ]

    # Prepare arrays for balanced score normalization.
    combo_rows = []
    for (p, k), vals in sorted(grouped.items()):
        def arr(metric: str) -> np.ndarray:
            return np.array([float(v[metric]) for v in vals if v.get(metric, "") != ""], dtype=float)

        combo_rows.append({
            "p": p,
            "k": k,
            "dataset_count": len(vals),
            "sil_mean_avg": float(np.mean(arr("sil_mean"))),
            "sil_mean_std_across_datasets": float(np.std(arr("sil_mean"))),
            "db_mean_avg": float(np.mean(arr("db_mean"))),
            "db_mean_std_across_datasets": float(np.std(arr("db_mean"))),
            "ch_mean_avg": float(np.mean(arr("ch_mean"))),
            "ch_mean_std_across_datasets": float(np.std(arr("ch_mean"))),
            "csr_mean_avg": float(np.mean(arr("csr_mean"))),
            "csr_mean_std_across_datasets": float(np.std(arr("csr_mean"))),
            "ml_rate_mean_avg": float(np.mean(arr("ml_rate_mean"))),
            "cl_rate_mean_avg": float(np.mean(arr("cl_rate_mean"))),
            "upload_hyper_avg": float(np.mean(arr("upload_hyper"))),
            "compression_hyper_percent_avg": float(np.mean(arr("compression_hyper_percent"))),
        })

    # Balanced score is for reference only. Higher is better.
    # We reward Silhouette, CSR, CH and penalize DB.
    def normalize(values: np.ndarray, higher_better: bool = True) -> np.ndarray:
        values = values.astype(float)
        v_min, v_max = np.nanmin(values), np.nanmax(values)
        if abs(v_max - v_min) < 1e-12:
            return np.ones_like(values) * 0.5
        norm = (values - v_min) / (v_max - v_min)
        return norm if higher_better else 1.0 - norm

    sils = np.array([r["sil_mean_avg"] for r in combo_rows], dtype=float)
    dbs = np.array([r["db_mean_avg"] for r in combo_rows], dtype=float)
    chs = np.array([r["ch_mean_avg"] for r in combo_rows], dtype=float)
    csrs = np.array([r["csr_mean_avg"] for r in combo_rows], dtype=float)

    sil_n = normalize(sils, True)
    db_n = normalize(dbs, False)
    ch_n = normalize(chs, True)
    csr_n = normalize(csrs, True)

    for idx, r in enumerate(combo_rows):
        r["balanced_score"] = float(0.40 * sil_n[idx] + 0.25 * db_n[idx] + 0.15 * ch_n[idx] + 0.20 * csr_n[idx])

    with open(AVG_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in combo_rows:
            writer.writerow({k: r.get(k, "") for k in fields})

    best = max(combo_rows, key=lambda r: r["balanced_score"])
    print(
        f"\n🏁 Balanced-score best combination: p={best['p']}, k={best['k']} | "
        f"score={best['balanced_score']:.4f}, "
        f"Sil={best['sil_mean_avg']:.4f}, DB={best['db_mean_avg']:.4f}, "
        f"CH={best['ch_mean_avg']:.4f}, CSR={best['csr_mean_avg']:.4f}"
    )


def export_nested_json() -> None:
    """Export nested JSON for quick inspection."""
    rows = read_csv_rows(SUMMARY_CSV)
    nested: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in rows:
        ds = row["dataset"]
        key = f"p{row['p']}_k{row['k']}"
        nested.setdefault(ds, {})[key] = {}
        for field in SUMMARY_FIELDS:
            if field in ["dataset"]:
                continue
            val = row.get(field, "")
            try:
                nested[ds][key][field] = float(val)
            except Exception:
                nested[ds][key][field] = val

    with open(NESTED_JSON, "w", encoding="utf-8") as f:
        json.dump(nested, f, indent=2, ensure_ascii=False)


def _grid_from_rows(rows: List[Dict[str, str]], metric: str) -> np.ndarray:
    grid = np.full((len(P_VALUES), len(K_VALUES)), np.nan, dtype=float)
    for row in rows:
        p = int(row["p"])
        k = int(row["k"])
        if p not in P_VALUES or k not in K_VALUES:
            continue
        pi = P_VALUES.index(p)
        ki = K_VALUES.index(k)
        grid[pi, ki] = float(row[metric])
    return grid


def plot_heatmap(grid: np.ndarray, title: str, out_path: str, fmt: str = ".3f") -> None:
    plt.figure(figsize=(7.5, 5.5))
    im = plt.imshow(grid, aspect="auto", origin="lower")
    plt.xticks(range(len(K_VALUES)), K_VALUES)
    plt.yticks(range(len(P_VALUES)), P_VALUES)
    plt.xlabel(r"$k_n$")
    plt.ylabel(r"$p$")
    plt.title(title)
    plt.colorbar(im)

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid[i, j]
            if np.isnan(val):
                text = "NA"
            else:
                text = f"{val:{fmt}}"
            plt.text(j, i, text, ha="center", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Saved figure: {out_path}")


def plot_all_heatmaps() -> None:
    """Generate paper-friendly average and dataset-level heatmaps."""
    avg_rows = read_csv_rows(AVG_SUMMARY_CSV)
    if avg_rows:
        metric_specs = [
            ("sil_mean_avg", "Average Silhouette over datasets", "avg_silhouette_heatmap.png", ".3f"),
            ("csr_mean_avg", "Average CSR over datasets", "avg_csr_heatmap.png", ".3f"),
            ("db_mean_avg", "Average Davies-Bouldin over datasets", "avg_db_heatmap.png", ".3f"),
            ("ch_mean_avg", "Average Calinski-Harabasz over datasets", "avg_ch_heatmap.png", ".1f"),
            ("balanced_score", "Balanced score over datasets", "avg_balanced_score_heatmap.png", ".3f"),
        ]
        for metric, title, fname, fmt in metric_specs:
            grid = _grid_from_rows(avg_rows, metric)
            plot_heatmap(grid, title, os.path.join(FIGURE_DIR, fname), fmt=fmt)

    # Dataset-level heatmaps for Silhouette and CSR.
    summary_rows = read_csv_rows(SUMMARY_CSV)
    by_dataset: Dict[str, List[Dict[str, str]]] = {}
    for row in summary_rows:
        by_dataset.setdefault(row["dataset"], []).append(row)

    for ds_name, rows in sorted(by_dataset.items()):
        for metric, label in [("sil_mean", "Silhouette"), ("csr_mean", "CSR")]:
            grid = _grid_from_rows(rows, metric)
            out_path = os.path.join(FIGURE_DIR, f"{ds_name}_{metric}_heatmap.png")
            plot_heatmap(grid, f"{ds_name} - {label}", out_path, fmt=".3f")


if __name__ == "__main__":
    run_pk_sensitivity_all_datasets()
