import os
import json
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== Configuration =====================
DATASETS = [f"Dataset{i}" for i in range(1, 7)]

PRODUCT_DIR = "product"
RESULT_DIR = "result"
OUT_DIR = os.path.join(RESULT_DIR, "constraint_consistency")
FIG_DIR = os.path.join("figures", "constraint_consistency")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# If True, train_dataset(ds_name) will be called when result/cluster_result_*.npz is missing.
# If you only want to analyze already generated results, set this to False.
AUTO_TRAIN_IF_MISSING = True

# File outputs
SUMMARY_CSV = os.path.join(OUT_DIR, "constraint_consistency_summary.csv")
SUMMARY_JSON = os.path.join(OUT_DIR, "constraint_consistency_summary.json")
LATEX_TABLE = os.path.join(OUT_DIR, "constraint_consistency_table.tex")
FIG_BAR = os.path.join(FIG_DIR, "constraint_consistency_rates.png")
FIG_PAIR_COUNTS = os.path.join(FIG_DIR, "constraint_pair_counts.png")


# ===================== Utility functions =====================
def _load_npz(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def _normalize_pairs(pairs) -> np.ndarray:
    """Return pair array with shape (n_pairs, 2)."""
    if pairs is None:
        return np.empty((0, 2), dtype=np.int64)
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = arr.reshape(-1, 2)
    return arr


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_constraint_metrics(
    cluster_pred: np.ndarray,
    must_link_pairs: np.ndarray,
    cannot_link_pairs: np.ndarray,
) -> Dict[str, float]:
    """Compute ML-rate, CL-rate and CSR using real business constraints."""
    cluster_pred = np.asarray(cluster_pred)
    must_link_pairs = _normalize_pairs(must_link_pairs)
    cannot_link_pairs = _normalize_pairs(cannot_link_pairs)

    n_nodes = len(cluster_pred)

    # Remove invalid pairs defensively.
    def valid_pairs(pairs: np.ndarray) -> np.ndarray:
        if len(pairs) == 0:
            return pairs
        mask = (
            (pairs[:, 0] >= 0)
            & (pairs[:, 1] >= 0)
            & (pairs[:, 0] < n_nodes)
            & (pairs[:, 1] < n_nodes)
            & (pairs[:, 0] != pairs[:, 1])
        )
        return pairs[mask]

    must_link_pairs = valid_pairs(must_link_pairs)
    cannot_link_pairs = valid_pairs(cannot_link_pairs)

    ml_total = int(len(must_link_pairs))
    cl_total = int(len(cannot_link_pairs))

    if ml_total > 0:
        ml_correct = int(np.sum(cluster_pred[must_link_pairs[:, 0]] == cluster_pred[must_link_pairs[:, 1]]))
    else:
        ml_correct = 0

    if cl_total > 0:
        cl_correct = int(np.sum(cluster_pred[cannot_link_pairs[:, 0]] != cluster_pred[cannot_link_pairs[:, 1]]))
    else:
        cl_correct = 0

    total_pairs = ml_total + cl_total
    total_correct = ml_correct + cl_correct

    return {
        "num_nodes": int(n_nodes),
        "num_ml": ml_total,
        "num_cl": cl_total,
        "num_constraints": total_pairs,
        "ml_satisfied": ml_correct,
        "cl_satisfied": cl_correct,
        "total_satisfied": total_correct,
        "ml_rate": round(_safe_rate(ml_correct, ml_total), 4),
        "cl_rate": round(_safe_rate(cl_correct, cl_total), 4),
        "csr": round(_safe_rate(total_correct, total_pairs), 4),
    }


def ensure_cluster_result(dataset_name: str) -> str:
    """Return the cluster result path, optionally training if it is missing."""
    result_path = os.path.join(RESULT_DIR, f"cluster_result_{dataset_name}.npz")
    if os.path.exists(result_path):
        return result_path

    if not AUTO_TRAIN_IF_MISSING:
        raise FileNotFoundError(
            f"Missing {result_path}. Run model.py first or set AUTO_TRAIN_IF_MISSING=True."
        )

    print(f"⚠️ Missing {result_path}; training {dataset_name} with current model.py ...")
    from model import train_dataset

    train_dataset(dataset_name)
    if not os.path.exists(result_path):
        raise FileNotFoundError(f"Training finished but {result_path} was not created.")
    return result_path


def analyze_one_dataset(dataset_name: str) -> Dict[str, float]:
    graph_path = os.path.join(PRODUCT_DIR, f"multi_view_graph_{dataset_name}.npz")
    graph_data = _load_npz(graph_path)

    if "must_link_pairs" not in graph_data.files or "cannot_link_pairs" not in graph_data.files:
        raise KeyError(
            f"{graph_path} does not contain must_link_pairs/cannot_link_pairs. "
            "Please run build_graph.py first."
        )

    must_link_pairs = _normalize_pairs(graph_data["must_link_pairs"])
    cannot_link_pairs = _normalize_pairs(graph_data["cannot_link_pairs"])

    result_path = ensure_cluster_result(dataset_name)
    result_data = _load_npz(result_path)

    if "cluster_pred" not in result_data.files:
        raise KeyError(f"{result_path} does not contain cluster_pred.")

    cluster_pred = result_data["cluster_pred"]
    metrics = compute_constraint_metrics(cluster_pred, must_link_pairs, cannot_link_pairs)

    # Include geometry-oriented metrics if available.
    optional_metric_map = {
        "silhouette": "silhouette",
        "ch": "ch",
        "db": "db",
    }
    for out_key, npz_key in optional_metric_map.items():
        if npz_key in result_data.files:
            try:
                metrics[out_key] = round(float(np.asarray(result_data[npz_key]).item()), 4)
            except Exception:
                metrics[out_key] = round(float(result_data[npz_key]), 4)

    # Include q-based constraint metrics if saved by model.py; these are auxiliary only.
    for key in ["csr_q", "ml_rate_q", "cl_rate_q"]:
        if key in result_data.files:
            try:
                metrics[key] = round(float(np.asarray(result_data[key]).item()), 4)
            except Exception:
                metrics[key] = round(float(result_data[key]), 4)

    metrics["dataset"] = dataset_name
    return metrics


# ===================== Output functions =====================
def build_latex_table(df: pd.DataFrame, out_path: str) -> None:
    """Create a compact LaTeX table for the paper."""
    table_df = df.copy()
    table_df = table_df[["dataset", "num_ml", "num_cl", "ml_rate", "cl_rate", "csr"]]

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Constraint consistency of the final clustering results}")
    lines.append(r"\label{tab:constraint_consistency}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & \#ML & \#CL & ML-rate & CL-rate & CSR \\")
    lines.append(r"\midrule")

    for _, row in table_df.iterrows():
        lines.append(
            f"{row['dataset']} & "
            f"{int(row['num_ml'])} & "
            f"{int(row['num_cl'])} & "
            f"{row['ml_rate']:.4f} & "
            f"{row['cl_rate']:.4f} & "
            f"{row['csr']:.4f} \\")

    # Average row for rates only; pair counts are summed.
    lines.append(r"\midrule")
    lines.append(
        f"Average & "
        f"{int(table_df['num_ml'].sum())} & "
        f"{int(table_df['num_cl'].sum())} & "
        f"{table_df['ml_rate'].mean():.4f} & "
        f"{table_df['cl_rate'].mean():.4f} & "
        f"{table_df['csr'].mean():.4f} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_constraint_rates(df: pd.DataFrame, out_path: str) -> None:
    datasets = df["dataset"].tolist()
    x = np.arange(len(datasets))
    width = 0.25

    plt.figure(figsize=(10, 4.8))
    plt.bar(x - width, df["ml_rate"], width, label="ML-rate")
    plt.bar(x, df["cl_rate"], width, label="CL-rate")
    plt.bar(x + width, df["csr"], width, label="CSR")

    plt.xticks(x, datasets)
    plt.ylim(0, 1.05)
    plt.xlabel("Dataset")
    plt.ylabel("Satisfaction rate")
    plt.title("Constraint consistency of final clustering results")
    plt.legend(ncol=3, frameon=False)
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_constraint_pair_counts(df: pd.DataFrame, out_path: str) -> None:
    datasets = df["dataset"].tolist()
    x = np.arange(len(datasets))
    width = 0.35

    plt.figure(figsize=(10, 4.8))
    plt.bar(x - width / 2, df["num_ml"], width, label="#ML")
    plt.bar(x + width / 2, df["num_cl"], width, label="#CL")
    plt.yscale("log")
    plt.xticks(x, datasets)
    plt.xlabel("Dataset")
    plt.ylabel("Number of constraints (log scale)")
    plt.title("Number of generated pairwise constraints")
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ===================== Main =====================
def main() -> pd.DataFrame:
    print("=" * 80)
    print("Constraint Consistency Analysis")
    print("=" * 80)

    rows = []
    for dataset_name in DATASETS:
        print(f"\n▶ Analyzing {dataset_name} ...")
        try:
            row = analyze_one_dataset(dataset_name)
            rows.append(row)
            print(
                f"✅ {dataset_name} | #ML={row['num_ml']} | #CL={row['num_cl']} | "
                f"ML-rate={row['ml_rate']:.4f} | CL-rate={row['cl_rate']:.4f} | CSR={row['csr']:.4f}"
            )
        except Exception as e:
            print(f"❌ {dataset_name} failed: {e}")

    if not rows:
        raise RuntimeError("No dataset was successfully analyzed.")

    df = pd.DataFrame(rows)
    df = df.sort_values("dataset").reset_index(drop=True)

    # Save full summary.
    df.to_csv(SUMMARY_CSV, index=False)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)

    build_latex_table(df, LATEX_TABLE)
    plot_constraint_rates(df, FIG_BAR)
    plot_constraint_pair_counts(df, FIG_PAIR_COUNTS)

    print("\n" + "=" * 80)
    print("Saved outputs:")
    print(f"CSV:   {SUMMARY_CSV}")
    print(f"JSON:  {SUMMARY_JSON}")
    print(f"LaTeX: {LATEX_TABLE}")
    print(f"Fig:   {FIG_BAR}")
    print(f"Fig:   {FIG_PAIR_COUNTS}")
    print("=" * 80)

    return df


if __name__ == "__main__":
    main()
