import csv
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.objects.log.obj import EventLog

import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
import model as dmchi_model
from model import train_dataset


# ===================== Experiment configuration =====================
DATASET_NAME = "Dataset4"
RAW_XES_PATH = "../data/BPI_Challenge_2019.xes"

# Use Dataset4 as the large-scale stress test.
SCALES = [0.2, 0.4, 0.6, 0.8, 1.0]
SCALE_LABELS = ["20%", "40%", "60%", "80%", "100%"]

# Use the final default parameters selected from the joint sensitivity analysis.
DEFAULT_P = 5
DEFAULT_KN = 3

# Repeat count. Set to 1 if runtime is a concern. Use 3 for paper-quality mean/std.
REPEAT_TIMES = 1
BASE_SEED = 42

# When True, existing sampled XES files will be reused.
REUSE_SAMPLED_XES = True

# When True, rows already present in RAW_CSV will be skipped.
RESUME = True

TEMP_DIR = Path("temp_xes/scalability")
RESULT_DIR = Path("result/scalability")
FIGURE_DIR = Path("figures/scalability")
PRODUCT_DIR = Path("product")

for d in [TEMP_DIR, RESULT_DIR, FIGURE_DIR, PRODUCT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_CSV = RESULT_DIR / "scalability_dataset4_raw.csv"
SUMMARY_CSV = RESULT_DIR / "scalability_dataset4_summary.csv"
LATEX_TABLE = RESULT_DIR / "scalability_dataset4_table.tex"


# ===================== Utilities =====================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_log(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw XES file not found: {path}")
    return xes_importer.apply(path, variant=xes_importer.Variants.ITERPARSE)


def count_events(log) -> int:
    return int(sum(len(trace) for trace in log))


def sample_log(original_log, scale: float, seed: int) -> EventLog:
    """Sample traces from the original EventLog and return a new EventLog."""
    total_cases = len(original_log)
    n_cases = max(10, int(round(total_cases * scale)))
    n_cases = min(n_cases, total_cases)

    rng = random.Random(seed)
    if scale >= 1.0:
        indices = list(range(total_cases))
    else:
        indices = sorted(rng.sample(range(total_cases), n_cases))

    sampled = EventLog()
    for idx in indices:
        sampled.append(original_log[idx])
    return sampled


def get_or_create_scaled_xes(original_log, scale: float, label: str, repeat_id: int) -> Tuple[str, int, int]:
    """Create a scaled XES file, or reuse it if it already exists."""
    xes_path = TEMP_DIR / f"{DATASET_NAME}_{label.replace('%', '')}_r{repeat_id}.xes"

    if REUSE_SAMPLED_XES and xes_path.exists():
        scaled_log = xes_importer.apply(str(xes_path), variant=xes_importer.Variants.ITERPARSE)
        return str(xes_path), len(scaled_log), count_events(scaled_log)

    sampled_log = sample_log(original_log, scale, seed=BASE_SEED + repeat_id)
    xes_exporter.apply(sampled_log, str(xes_path))
    return str(xes_path), len(sampled_log), count_events(sampled_log)


def refresh_graph_vocab_for_dataset() -> None:
    """Refresh build_graph global vocabulary after new centroid traces are generated."""
    # Keep vocabulary construction isolated to Dataset4 for this scalability experiment.
    if hasattr(graph, "DATASETS"):
        graph.DATASETS = [{"name": DATASET_NAME}]
    graph.GLOBAL_NGRAM_VOCAB, graph.GLOBAL_RES_VOCAB = graph.build_global_vocabs()


def count_centroid_uploads() -> Dict[str, float]:
    """Count valid hyper-instances and uploaded centroid traces/events."""
    centroid_json = PRODUCT_DIR / f"centroids_result_{DATASET_NAME}.json"
    centroid_xes = PRODUCT_DIR / f"centroid_traces_{DATASET_NAME}.xes"

    if not centroid_json.exists():
        raise FileNotFoundError(f"Missing centroid json: {centroid_json}")
    if not centroid_xes.exists():
        raise FileNotFoundError(f"Missing centroid traces: {centroid_xes}")

    with open(centroid_json, "r", encoding="utf-8") as f:
        centroids = json.load(f)

    num_hyper = len(centroids)
    num_centroid_traces = int(sum(len(v) for v in centroids.values()))
    avg_p = float(num_centroid_traces / num_hyper) if num_hyper > 0 else 0.0

    centroid_log = xes_importer.apply(str(centroid_xes), variant=xes_importer.Variants.ITERPARSE)
    centroid_event_count = count_events(centroid_log)

    # Single-centroid baseline: one representative trace for each valid hyper-instance.
    # We approximate its event count by selecting the first centroid from each hyper-instance.
    trace_lengths = {}
    for trace in centroid_log:
        tid = str(trace.attributes.get("case:concept:name", trace.attributes.get("concept:name", ""))).strip()
        trace_lengths[tid] = len(trace)

    single_event_count = 0
    for _, centroid_list in centroids.items():
        if len(centroid_list) == 0:
            continue
        tid = str(centroid_list[0][0]).strip()
        single_event_count += trace_lengths.get(tid, 0)

    return {
        "num_hyper_instances": int(num_hyper),
        "uploaded_centroid_traces": int(num_centroid_traces),
        "avg_centroids_per_hyper": float(avg_p),
        "uploaded_centroid_events": int(centroid_event_count),
        "single_centroid_events": int(single_event_count),
    }


def count_graph_edges() -> Dict[str, float]:
    """Count nonzero off-diagonal edges in each view and their average."""
    graph_file = PRODUCT_DIR / f"multi_view_graph_{DATASET_NAME}.npz"
    if not graph_file.exists():
        raise FileNotFoundError(f"Missing graph file: {graph_file}")

    arr = np.load(graph_file, allow_pickle=True)
    edge_counts = {}
    for view_key in ["adj_cf", "adj_org", "adj_per"]:
        adj = arr[view_key]
        # Count undirected off-diagonal edges after symmetrization. Self-loops are excluded.
        edges = int(np.count_nonzero(np.triu(adj > 0, k=1)))
        edge_counts[f"edges_{view_key.replace('adj_', '')}"] = edges
    edge_counts["edges_avg"] = float(np.mean(list(edge_counts.values())))
    edge_counts["edges_total_three_views"] = int(sum(v for k, v in edge_counts.items() if k.startswith("edges_") and k != "edges_avg"))
    return edge_counts


def read_training_metrics() -> Dict[str, float]:
    result_file = Path("result") / f"cluster_result_{DATASET_NAME}.npz"
    if not result_file.exists():
        raise FileNotFoundError(f"Missing training result file: {result_file}")
    arr = np.load(result_file, allow_pickle=True)

    def _get(name: str, default: float = np.nan) -> float:
        if name not in arr.files:
            return float(default)
        val = arr[name]
        try:
            return float(val.item())
        except Exception:
            return float(val)

    return {
        "silhouette": _get("silhouette"),
        "ch": _get("ch"),
        "db": _get("db"),
        "csr": _get("csr"),
        "csr_q": _get("csr_q"),
        "ml_rate_q": _get("ml_rate_q"),
        "cl_rate_q": _get("cl_rate_q"),
    }


def existing_rows() -> set:
    if not RAW_CSV.exists() or not RESUME:
        return set()
    df = pd.read_csv(RAW_CSV)
    keys = set()
    for _, row in df.iterrows():
        keys.add((str(row["scale_label"]), int(row["repeat"])))
    return keys


def append_raw_row(row: Dict) -> None:
    file_exists = RAW_CSV.exists()
    with open(RAW_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ===================== DMCHI pipeline =====================
def run_dmchi_pipeline(xes_path: str) -> Dict[str, float]:
    """Run the full pipeline and return runtime breakdown plus metrics."""
    # Structural defaults.
    graph.KNN_NEIGHBORS = DEFAULT_KN
    if hasattr(dmchi_model, "GAMMA2"):
        # Keep the default value already configured in model.py.
        pass

    t0 = time.perf_counter()
    data.readfile(DATASET_NAME, xes_path)
    t1 = time.perf_counter()

    hyper.run_centroid_pipeline(
        dataset_name=DATASET_NAME,
        RAW_XES_PATH=xes_path,
        K=DEFAULT_P,
    )
    t2 = time.perf_counter()

    refresh_graph_vocab_for_dataset()
    graph.build_multi_view_graph(ds_name=DATASET_NAME)
    t3 = time.perf_counter()

    train_dataset(DATASET_NAME)
    t4 = time.perf_counter()

    runtime = {
        "feature_time_s": t1 - t0,
        "hyper_time_s": t2 - t1,
        "graph_time_s": t3 - t2,
        "train_time_s": t4 - t3,
        "total_time_s": t4 - t0,
    }

    runtime.update(read_training_metrics())
    runtime.update(count_centroid_uploads())
    runtime.update(count_graph_edges())
    return runtime


# ===================== Summary and plotting =====================
def build_summary() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)

    group_cols = ["scale", "scale_label"]
    metric_cols = [
        "cases", "events", "num_hyper_instances", "uploaded_centroid_traces",
        "avg_centroids_per_hyper", "uploaded_centroid_events", "single_centroid_events",
        "edges_cf", "edges_org", "edges_per", "edges_avg", "edges_total_three_views",
        "feature_time_s", "hyper_time_s", "graph_time_s", "train_time_s", "total_time_s",
        "silhouette", "ch", "db", "csr", "trace_upload_ratio_pct", "event_upload_ratio_pct",
    ]

    agg = {}
    for col in metric_cols:
        if col in df.columns:
            agg[col] = ["mean", "std"]

    summary = df.groupby(group_cols).agg(agg).reset_index()
    summary.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in summary.columns]
    summary = summary.sort_values("scale")
    summary.to_csv(SUMMARY_CSV, index=False)
    return summary


def _mean(summary: pd.DataFrame, col: str) -> np.ndarray:
    return summary[f"{col}_mean"].to_numpy(dtype=float)


def _std(summary: pd.DataFrame, col: str) -> np.ndarray:
    std_col = f"{col}_std"
    if std_col not in summary.columns:
        return np.zeros(len(summary))
    return np.nan_to_num(summary[std_col].to_numpy(dtype=float), nan=0.0)


def plot_runtime_quality(summary: pd.DataFrame) -> None:
    labels = summary["scale_label"].tolist()
    x = np.arange(len(labels))

    total_time = _mean(summary, "total_time_s")
    sil = _mean(summary, "silhouette")
    csr = _mean(summary, "csr")

    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.bar(x, total_time, width=0.55, alpha=0.75, label="Total runtime")
    ax1.set_ylabel("Runtime (s)")
    ax1.set_xlabel("Data scale")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, sil, marker="o", linewidth=2.0, label="Silhouette")
    ax2.plot(x, csr, marker="s", linewidth=2.0, label="CSR")
    ax2.set_ylabel("Clustering quality / rule consistency")
    ax2.set_ylim(0, max(1.0, np.nanmax([sil, csr]) * 1.15))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    plt.title("Scalability on Dataset4: runtime and quality")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "scalability_runtime_quality.png", dpi=300)
    plt.close(fig)


def plot_graph_size(summary: pd.DataFrame) -> None:
    labels = summary["scale_label"].tolist()
    x = np.arange(len(labels))

    hyper_count = _mean(summary, "num_hyper_instances")
    centroid_count = _mean(summary, "uploaded_centroid_traces")
    edge_avg = _mean(summary, "edges_avg")

    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.plot(x, hyper_count, marker="o", linewidth=2.0, label="Hyper-instances")
    ax1.plot(x, centroid_count, marker="s", linewidth=2.0, label="Uploaded centroid traces")
    ax1.set_ylabel("Count")
    ax1.set_xlabel("Data scale")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.bar(x, edge_avg, width=0.45, alpha=0.35, label="Average graph edges")
    ax2.set_ylabel("Average edges per view")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    plt.title("Scalability on Dataset4: hyper-instance and graph size")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "scalability_graph_size.png", dpi=300)
    plt.close(fig)


def plot_runtime_breakdown(summary: pd.DataFrame) -> None:
    labels = summary["scale_label"].tolist()
    x = np.arange(len(labels))

    feature = _mean(summary, "feature_time_s")
    hyper_t = _mean(summary, "hyper_time_s")
    graph_t = _mean(summary, "graph_time_s")
    train_t = _mean(summary, "train_time_s")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x, feature, label="Feature extraction")
    ax.bar(x, hyper_t, bottom=feature, label="Hyper-instance generation")
    ax.bar(x, graph_t, bottom=feature + hyper_t, label="Graph construction")
    ax.bar(x, train_t, bottom=feature + hyper_t + graph_t, label="Model training")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Data scale")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Runtime breakdown under different data scales")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "scalability_runtime_breakdown.png", dpi=300)
    plt.close(fig)


def generate_latex_table(summary: pd.DataFrame) -> None:
    rows = []
    for _, r in summary.iterrows():
        rows.append({
            "Scale": r["scale_label"],
            "Cases": int(round(r["cases_mean"])),
            "Events": int(round(r["events_mean"])),
            "Hyper-inst.": int(round(r["num_hyper_instances_mean"])),
            "Edges": int(round(r["edges_avg_mean"])),
            "Time (s)": f"{r['total_time_s_mean']:.2f}",
            "Silhouette": f"{r['silhouette_mean']:.3f}",
            "CSR": f"{r['csr_mean']:.3f}",
            "Trace ratio (\%)": f"{r['trace_upload_ratio_pct_mean']:.3f}",
            "Event ratio (\%)": f"{r['event_upload_ratio_pct_mean']:.3f}",
        })

    table_df = pd.DataFrame(rows)
    table_csv = RESULT_DIR / "scalability_dataset4_table.csv"
    table_df.to_csv(table_csv, index=False)

    latex = table_df.to_latex(
        index=False,
        escape=False,
        column_format="lrrrrrrrrr",
        caption="Scalability statistics on Dataset4 under different data scales.",
        label="tab:scalability_dataset4",
    )

    # Light post-processing for better paper style.
    latex = latex.replace("\\toprule", "\\toprule")
    with open(LATEX_TABLE, "w", encoding="utf-8") as f:
        f.write(latex)


def create_all_outputs() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing raw scalability results: {RAW_CSV}")
    summary = build_summary()
    plot_runtime_quality(summary)
    plot_graph_size(summary)
    plot_runtime_breakdown(summary)
    generate_latex_table(summary)
    print(f"\nSaved summary: {SUMMARY_CSV}")
    print(f"Saved LaTeX table: {LATEX_TABLE}")
    print(f"Saved figures to: {FIGURE_DIR}")


# ===================== Main experiment =====================
def run_scalability_experiment() -> None:
    print("=" * 90)
    print("DMCHI Scalability Analysis on Dataset4")
    print("=" * 90)
    print(f"Raw XES: {RAW_XES_PATH}")
    print(f"Default parameters: p={DEFAULT_P}, k_n={DEFAULT_KN}")
    print(f"Scales: {SCALE_LABELS}")
    print(f"Repeats: {REPEAT_TIMES}")

    original_log = load_log(RAW_XES_PATH)
    done = existing_rows()

    for scale, label in zip(SCALES, SCALE_LABELS):
        for repeat_id in range(REPEAT_TIMES):
            key = (label, repeat_id)
            if key in done:
                print(f"\nSkip existing result: scale={label}, repeat={repeat_id}")
                continue

            print("\n" + "-" * 90)
            print(f"Scale={label}, repeat={repeat_id}")
            print("-" * 90)

            set_seed(BASE_SEED + repeat_id)
            xes_path, n_cases, n_events = get_or_create_scaled_xes(original_log, scale, label, repeat_id)
            print(f"Sampled log: cases={n_cases}, events={n_events}, file={xes_path}")

            stats = run_dmchi_pipeline(xes_path)

            row = {
                "dataset": DATASET_NAME,
                "scale": scale,
                "scale_label": label,
                "repeat": repeat_id,
                "cases": n_cases,
                "events": n_events,
                **stats,
            }

            # Communication ratios under the proposed multi-centroid upload.
            row["trace_upload_ratio_pct"] = 100.0 * row["uploaded_centroid_traces"] / max(row["cases"], 1)
            row["event_upload_ratio_pct"] = 100.0 * row["uploaded_centroid_events"] / max(row["events"], 1)

            append_raw_row(row)
            print(
                f"Done: total_time={row['total_time_s']:.2f}s, "
                f"sil={row['silhouette']:.4f}, csr={row['csr']:.4f}, "
                f"hyper={row['num_hyper_instances']}, edges_avg={row['edges_avg']:.1f}, "
                f"trace_ratio={row['trace_upload_ratio_pct']:.3f}%"
            )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    create_all_outputs()
    print("\nAll scalability analysis outputs have been generated.")


if __name__ == "__main__":
    run_scalability_experiment()
