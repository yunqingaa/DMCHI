"""
Constraint quantity and noise robustness experiment for DMCHI.

Purpose
-------
This script evaluates whether the pairwise rule-aware regularization in DMCHI is
robust to different amounts of available constraints and moderate constraint noise.
It is designed to complement the Constraint Consistency Analysis and the gamma_2
sensitivity experiment.

Experiment design
-----------------
1. Constraint ratio in {5%, 10%, 20%, 50%, 100%}
   - A fraction of the clean must-link and cannot-link pairs is sampled and used
     for training.
2. Noise ratio in {0%, 10%, 20%, 30%}
   - A fraction of the sampled training constraints is randomly flipped:
     must-link -> cannot-link, cannot-link -> must-link.
3. Evaluation is performed against the full clean constraint set, not the noisy
   training set. This measures whether noisy supervision harms true rule
   consistency.
4. Metrics: Silhouette, DB, CSR, ML-rate, CL-rate.

Run
---
python constraint_robustness_experiment_replacement.py

Expected project layout
-----------------------
- getdata.py
- Hyper_Instance.py
- build_graph.py
- model.py
- product/multi_view_graph_Dataset*.npz, or ../data/*.xes raw logs to rebuild them

Outputs
-------
constraint_robustness/constraint_robustness_raw.csv
constraint_robustness/constraint_robustness_summary.csv
constraint_robustness/constraint_ratio_table.tex
constraint_robustness/noise_ratio_table.tex
figures/constraint_robustness/constraint_ratio_effect.png
figures/constraint_robustness/noise_ratio_effect.png
figures/constraint_robustness/csr_heatmap.png
figures/constraint_robustness/silhouette_heatmap.png
"""

from __future__ import annotations

import gc
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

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

# The selected default structural parameters from the main paper.
DEFAULT_P = 5
DEFAULT_KN = 3
DEFAULT_GAMMA1 = 1.0
DEFAULT_GAMMA2 = 0.2
DEFAULT_GAMMA3 = 0.01

CONSTRAINT_RATIOS = [0.05, 0.10, 0.20, 0.50, 1.00]
NOISE_RATIOS = [0.00, 0.10, 0.20, 0.30]

# Full grid can be expensive: 6 datasets * 5 ratios * 4 noises * 3 repeats.
# For a quick smoke test, set REPEAT_TIMES = 1 and DATASETS = DATASETS[:1].
REPEAT_TIMES = 3
BASE_SEED = 42

# Rebuild default graph once per dataset if raw XES exists. Set False if you are
# sure product/multi_view_graph_Dataset*.npz already corresponds to p=5, k_n=3.
REBUILD_DEFAULT_GRAPH_IF_RAW_EXISTS = False

PRODUCT_DIR = Path("product")
RESULT_DIR = Path("constraint_robustness")
FIGURE_DIR = Path("figures") / "constraint_robustness"
ARCHIVE_DIR = RESULT_DIR / "cluster_outputs"
for d in [PRODUCT_DIR, RESULT_DIR, FIGURE_DIR, ARCHIVE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_CSV = RESULT_DIR / "constraint_robustness_raw.csv"
SUMMARY_CSV = RESULT_DIR / "constraint_robustness_summary.csv"
RATIO_TABLE_TEX = RESULT_DIR / "constraint_ratio_table.tex"
NOISE_TABLE_TEX = RESULT_DIR / "noise_ratio_table.tex"

# ===================== General utilities =====================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def graph_path(ds_name: str) -> Path:
    return PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz"


def feature_path(ds_name: str) -> Path:
    return PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"


def ensure_features_exist(ds_name: str, raw_path: str) -> None:
    if feature_path(ds_name).exists():
        return
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Feature file is missing and raw XES is unavailable: {raw_path}"
        )
    print(f"📦 Generate multi-view features for {ds_name}")
    data.readfile(ds_name, raw_path)


def refresh_graph_vocabs() -> None:
    if hasattr(graph, "build_global_vocabs"):
        graph.GLOBAL_NGRAM_VOCAB, graph.GLOBAL_RES_VOCAB = graph.build_global_vocabs()
        print(
            f"🔄 Refreshed graph vocabs | ngrams={len(graph.GLOBAL_NGRAM_VOCAB)}, "
            f"resources={len(graph.GLOBAL_RES_VOCAB)}"
        )


def ensure_default_graph(ds_name: str, raw_path: str) -> None:
    """Ensure product/multi_view_graph_{ds}.npz exists for the default p/k_n.

    If raw data is unavailable, the existing graph file is used. This makes the
    script usable in environments where only intermediate product files exist.
    """
    gpath = graph_path(ds_name)
    raw_exists = os.path.exists(raw_path)

    if gpath.exists() and not (REBUILD_DEFAULT_GRAPH_IF_RAW_EXISTS and raw_exists):
        print(f"✅ Use existing graph for {ds_name}: {gpath}")
        return

    if not raw_exists:
        if gpath.exists():
            print(f"⚠️ Raw XES unavailable; use existing graph for {ds_name}: {gpath}")
            return
        raise FileNotFoundError(
            f"Neither raw XES nor graph file exists for {ds_name}: {raw_path}, {gpath}"
        )

    print(f"\n🧱 Rebuild default graph for {ds_name} | p={DEFAULT_P}, k_n={DEFAULT_KN}")
    ensure_features_exist(ds_name, raw_path)
    hyper.run_centroid_pipeline(dataset_name=ds_name, RAW_XES_PATH=raw_path, K=DEFAULT_P)
    if hasattr(graph, "KNN_NEIGHBORS"):
        graph.KNN_NEIGHBORS = DEFAULT_KN
    refresh_graph_vocabs()
    graph.build_multi_view_graph(ds_name)


def kmeans_fit_predict(x: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    try:
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto").fit_predict(x)
    except TypeError:
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(x)


def kmeans_fit(x: np.ndarray, n_clusters: int, seed: int) -> KMeans:
    try:
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto").fit(x)
    except TypeError:
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(x)


def safe_clustering_metrics(embedding: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    if len(np.unique(labels)) < 2 or len(labels) <= len(np.unique(labels)):
        return {"silhouette": np.nan, "ch": np.nan, "db": np.nan}
    try:
        sil = float(silhouette_score(embedding, labels))
    except Exception:
        sil = np.nan
    try:
        ch = float(calinski_harabasz_score(embedding, labels))
    except Exception:
        ch = np.nan
    try:
        db = float(davies_bouldin_score(embedding, labels))
    except Exception:
        db = np.nan
    return {"silhouette": sil, "ch": ch, "db": db}

# ===================== Constraint sampling and perturbation =====================


def canonical_pair(pair: Sequence[int]) -> Tuple[int, int]:
    i, j = int(pair[0]), int(pair[1])
    return (i, j) if i <= j else (j, i)


def canonical_set(pairs: np.ndarray) -> set[Tuple[int, int]]:
    if pairs is None or len(pairs) == 0:
        return set()
    return {canonical_pair(p) for p in pairs if int(p[0]) != int(p[1])}


def set_to_array(pairs: set[Tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs), dtype=np.int64)


def sample_pair_set(pairs: np.ndarray, ratio: float, rng: np.random.Generator) -> set[Tuple[int, int]]:
    pair_list = sorted(canonical_set(pairs))
    n = len(pair_list)
    if n == 0 or ratio <= 0:
        return set()
    k = int(round(n * ratio))
    k = max(1, min(n, k))
    idx = rng.choice(n, size=k, replace=False)
    return {pair_list[int(i)] for i in idx}


def make_noisy_constraints(
    full_ml: np.ndarray,
    full_cl: np.ndarray,
    constraint_ratio: float,
    noise_ratio: float,
    seed: int,
) -> Dict[str, np.ndarray | int | float]:
    """Sample constraints and flip a fraction of them for training.

    Returns both clean selected constraints and noisy training constraints.
    Evaluation should use the full clean constraints, while training should use
    ml_train/cl_train.
    """
    rng = np.random.default_rng(seed)

    selected_ml = sample_pair_set(full_ml, constraint_ratio, rng)
    selected_cl = sample_pair_set(full_cl, constraint_ratio, rng)

    # Remove accidental overlaps. If a pair appears in both clean sets, keep it
    # in cannot-link because cannot-link is usually the more restrictive relation.
    overlap = selected_ml & selected_cl
    if overlap:
        selected_ml -= overlap

    clean_ml = set(selected_ml)
    clean_cl = set(selected_cl)

    labeled_pairs = [("ml", p) for p in sorted(clean_ml)] + [("cl", p) for p in sorted(clean_cl)]
    total = len(labeled_pairs)
    flip_n = int(round(total * noise_ratio))
    flip_n = min(total, max(0, flip_n))

    noisy_ml = set(clean_ml)
    noisy_cl = set(clean_cl)

    if flip_n > 0 and total > 0:
        flip_indices = rng.choice(total, size=flip_n, replace=False)
        for idx in flip_indices:
            typ, pair = labeled_pairs[int(idx)]
            if typ == "ml":
                noisy_ml.discard(pair)
                noisy_cl.add(pair)
            else:
                noisy_cl.discard(pair)
                noisy_ml.add(pair)

    # Ensure no pair is simultaneously ML and CL after perturbation.
    overlap2 = noisy_ml & noisy_cl
    if overlap2:
        # Keep flipped/noisy conflict as cannot-link by default.
        noisy_ml -= overlap2

    return {
        "ml_clean_selected": set_to_array(clean_ml),
        "cl_clean_selected": set_to_array(clean_cl),
        "ml_train": set_to_array(noisy_ml),
        "cl_train": set_to_array(noisy_cl),
        "num_selected_ml": len(clean_ml),
        "num_selected_cl": len(clean_cl),
        "num_train_ml": len(noisy_ml),
        "num_train_cl": len(noisy_cl),
        "num_flipped": flip_n,
    }


def constraint_rates(labels: np.ndarray, ml_pairs: np.ndarray, cl_pairs: np.ndarray) -> Dict[str, float]:
    ml_total = int(len(ml_pairs)) if ml_pairs is not None else 0
    cl_total = int(len(cl_pairs)) if cl_pairs is not None else 0

    ml_sat = 0
    cl_sat = 0

    if ml_total > 0:
        ml_pairs = np.asarray(ml_pairs, dtype=np.int64)
        ml_sat = int(np.sum(labels[ml_pairs[:, 0]] == labels[ml_pairs[:, 1]]))

    if cl_total > 0:
        cl_pairs = np.asarray(cl_pairs, dtype=np.int64)
        cl_sat = int(np.sum(labels[cl_pairs[:, 0]] != labels[cl_pairs[:, 1]]))

    total = ml_total + cl_total
    csr = (ml_sat + cl_sat) / total if total > 0 else np.nan
    ml_rate = ml_sat / ml_total if ml_total > 0 else np.nan
    cl_rate = cl_sat / cl_total if cl_total > 0 else np.nan

    return {
        "csr": float(csr),
        "ml_rate": float(ml_rate),
        "cl_rate": float(cl_rate),
        "ml_satisfied": ml_sat,
        "cl_satisfied": cl_sat,
        "num_ml_eval": ml_total,
        "num_cl_eval": cl_total,
    }

# ===================== Training with injected constraints =====================


def train_with_custom_constraints(
    ds_name: str,
    ml_train: np.ndarray,
    cl_train: np.ndarray,
    seed: int,
    gamma2: float = DEFAULT_GAMMA2,
) -> Dict[str, np.ndarray | float]:
    """Train DMCHI on one dataset using externally supplied constraints."""
    set_seed(seed)

    cf, org, per, adj_cf, adj_org, adj_per, _, _ = dmchi_model.load_data(ds_name)

    net = dmchi_model.MultiViewGAT(
        dim_cf=cf.shape[1],
        dim_org=org.shape[1],
        dim_per=per.shape[1],
    ).to(dmchi_model.DEVICE)
    loss_fn = dmchi_model.LossModule()
    optimizer = torch.optim.Adam(net.parameters(), lr=dmchi_model.LR, weight_decay=1e-5)

    start = time.perf_counter()

    # Stage A: reconstruction-only pretraining.
    net.train()
    for _ in range(dmchi_model.PRETRAIN_EPOCHS):
        optimizer.zero_grad()
        z, _ = net(cf, org, per, adj_cf, adj_org, adj_per)
        l_rec = loss_fn.recon_loss(z, [adj_cf, adj_org, adj_per])
        l_rec.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), dmchi_model.CLIP_VALUE)
        optimizer.step()

    # Initialize centers with KMeans.
    with torch.no_grad():
        z_init, _ = net(cf, org, per, adj_cf, adj_org, adj_per)
        z_np = z_init.detach().cpu().numpy()
        km = kmeans_fit(z_np, dmchi_model.CLUSTER_NUM, seed)
        centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, device=dmchi_model.DEVICE)

    # Stage B: joint optimization with custom constraints.
    for epoch in range(dmchi_model.EPOCHS):
        optimizer.zero_grad()
        z, _ = net(cf, org, per, adj_cf, adj_org, adj_per)
        losses = loss_fn(
            z,
            centers,
            [adj_cf, adj_org, adj_per],
            must_link_pairs=ml_train,
            cannot_link_pairs=cl_train,
        )

        gamma2_eff = 0.0
        if epoch >= dmchi_model.WARMUP_EPOCHS and len(ml_train) + len(cl_train) > 0:
            gamma2_eff = gamma2 * min(1.0, (epoch - dmchi_model.WARMUP_EPOCHS + 1) / 5.0)

        total_loss = (
            losses["l_clu"]
            + DEFAULT_GAMMA1 * losses["l_rec"]
            + gamma2_eff * losses["l_con"]
            + DEFAULT_GAMMA3 * losses["l_ent"]
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), dmchi_model.CLIP_VALUE)
        optimizer.step()

        if (epoch + 1) % dmchi_model.KMEANS_UPDATE_EVERY == 0:
            with torch.no_grad():
                z_np = z.detach().cpu().numpy()
                km = kmeans_fit(z_np, dmchi_model.CLUSTER_NUM, seed)
                centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, device=dmchi_model.DEVICE)

    train_time = time.perf_counter() - start

    # Final embedding and final KMeans partition.
    net.eval()
    with torch.no_grad():
        embedding_t, view_w = net(cf, org, per, adj_cf, adj_org, adj_per)
        embedding_t = F.normalize(embedding_t, p=2, dim=1)
        embedding = embedding_t.detach().cpu().numpy()
        view_weights = view_w.detach().cpu().numpy().ravel() if view_w is not None else np.full(3, np.nan)

    if np.var(embedding) < 1e-8:
        embedding = embedding + np.random.normal(0, 1e-4, embedding.shape)

    labels = kmeans_fit_predict(embedding, dmchi_model.CLUSTER_NUM, seed)
    metrics = safe_clustering_metrics(embedding, labels)

    return {
        "embedding": embedding,
        "cluster_pred": labels,
        "train_time_sec": float(train_time),
        "view_cf": float(view_weights[0]) if len(view_weights) > 0 else np.nan,
        "view_org": float(view_weights[1]) if len(view_weights) > 1 else np.nan,
        "view_per": float(view_weights[2]) if len(view_weights) > 2 else np.nan,
        **metrics,
    }


def archive_cluster_output(
    ds_name: str,
    constraint_ratio: float,
    noise_ratio: float,
    repeat_id: int,
    result: Dict[str, np.ndarray | float],
) -> None:
    ratio_tag = str(constraint_ratio).replace(".", "p")
    noise_tag = str(noise_ratio).replace(".", "p")
    out = ARCHIVE_DIR / f"cluster_{ds_name}_cr{ratio_tag}_nr{noise_tag}_r{repeat_id}.npz"
    np.savez(
        out,
        embedding=result["embedding"],
        cluster_pred=result["cluster_pred"],
        silhouette=result["silhouette"],
        ch=result["ch"],
        db=result["db"],
        train_time_sec=result["train_time_sec"],
    )

# ===================== Reporting =====================


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["constraint_ratio", "noise_ratio"]
    metrics = [
        "silhouette",
        "db",
        "ch",
        "csr_full_clean",
        "ml_rate_full_clean",
        "cl_rate_full_clean",
        "csr_observed_clean",
        "csr_noisy_train",
        "train_time_sec",
        "num_selected_ml",
        "num_selected_cl",
        "num_flipped",
    ]

    agg = df.groupby(group_cols)[metrics].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]) for col in agg.columns.to_flat_index()]
    return agg


def make_latex_tables(summary: pd.DataFrame) -> None:
    # Main table 1: effect of constraint quantity when noise = 0.
    clean = summary[np.isclose(summary["noise_ratio"], 0.0)].copy()
    clean["Constraint ratio"] = (clean["constraint_ratio"] * 100).round(0).astype(int).astype(str)  + "\\%"
    clean_table = clean[[
        "Constraint ratio",
        "silhouette_mean",
        "db_mean",
        "csr_full_clean_mean",
        "ml_rate_full_clean_mean",
        "cl_rate_full_clean_mean",
    ]].rename(columns={
        "silhouette_mean": "Silhouette $\\uparrow$",
        "db_mean": "DB $\\downarrow$",
        "csr_full_clean_mean": "CSR $\\uparrow$",
        "ml_rate_full_clean_mean": "ML-rate $\\uparrow$",
        "cl_rate_full_clean_mean": "CL-rate $\\uparrow$",
    })
    clean_table.to_latex(
        RATIO_TABLE_TEX,
        index=False,
        escape=False,
        float_format="%.4f",
        caption="Effect of constraint quantity on DMCHI. Results are evaluated against the full clean constraint set.",
        label="tab:constraint_ratio_robustness",
    )

    # Main table 2: effect of noise at full constraint availability.
    noisy = summary[np.isclose(summary["constraint_ratio"], 1.0)].copy()
    noisy["Noise ratio"] = (noisy["noise_ratio"] * 100).round(0).astype(int).astype(str)  + "\\%"
    noisy_table = noisy[[
        "Noise ratio",
        "silhouette_mean",
        "db_mean",
        "csr_full_clean_mean",
        "ml_rate_full_clean_mean",
        "cl_rate_full_clean_mean",
    ]].rename(columns={
        "silhouette_mean": "Silhouette $\\uparrow$",
        "db_mean": "DB $\\downarrow$",
        "csr_full_clean_mean": "CSR $\\uparrow$",
        "ml_rate_full_clean_mean": "ML-rate $\\uparrow$",
        "cl_rate_full_clean_mean": "CL-rate $\\uparrow$",
    })
    noisy_table.to_latex(
        NOISE_TABLE_TEX,
        index=False,
        escape=False,
        float_format="%.4f",
        caption="Effect of constraint noise on DMCHI. Training constraints are perturbed, while evaluation is performed against the full clean constraint set.",
        label="tab:constraint_noise_robustness",
    )


def plot_constraint_ratio_effect(summary: pd.DataFrame) -> None:
    df = summary[np.isclose(summary["noise_ratio"], 0.0)].sort_values("constraint_ratio")
    x = df["constraint_ratio"].to_numpy() * 100

    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ax1.plot(x, df["csr_full_clean_mean"], marker="o", label="CSR")
    ax1.fill_between(
        x,
        df["csr_full_clean_mean"] - df["csr_full_clean_std"].fillna(0),
        df["csr_full_clean_mean"] + df["csr_full_clean_std"].fillna(0),
        alpha=0.15,
    )
    ax1.set_xlabel("Constraint ratio (%)")
    ax1.set_ylabel("CSR")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(x, df["silhouette_mean"], marker="s", label="Silhouette")
    ax2.fill_between(
        x,
        df["silhouette_mean"] - df["silhouette_std"].fillna(0),
        df["silhouette_mean"] + df["silhouette_std"].fillna(0),
        alpha=0.12,
    )
    ax2.set_ylabel("Silhouette")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("Effect of constraint quantity")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "constraint_ratio_effect.png", dpi=300)
    plt.close()


def plot_noise_ratio_effect(summary: pd.DataFrame) -> None:
    df = summary[np.isclose(summary["constraint_ratio"], 1.0)].sort_values("noise_ratio")
    x = df["noise_ratio"].to_numpy() * 100

    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ax1.plot(x, df["csr_full_clean_mean"], marker="o", label="CSR")
    ax1.fill_between(
        x,
        df["csr_full_clean_mean"] - df["csr_full_clean_std"].fillna(0),
        df["csr_full_clean_mean"] + df["csr_full_clean_std"].fillna(0),
        alpha=0.15,
    )
    ax1.set_xlabel("Noise ratio (%)")
    ax1.set_ylabel("CSR")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(x, df["silhouette_mean"], marker="s", label="Silhouette")
    ax2.fill_between(
        x,
        df["silhouette_mean"] - df["silhouette_std"].fillna(0),
        df["silhouette_mean"] + df["silhouette_std"].fillna(0),
        alpha=0.12,
    )
    ax2.set_ylabel("Silhouette")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title("Effect of constraint noise")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "noise_ratio_effect.png", dpi=300)
    plt.close()


def plot_heatmap(summary: pd.DataFrame, value_col: str, filename: str, title: str) -> None:
    pivot = summary.pivot(index="noise_ratio", columns="constraint_ratio", values=value_col)
    x_labels = [f"{int(c * 100)}%" for c in pivot.columns]
    y_labels = [f"{int(r * 100)}%" for r in pivot.index]

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Constraint ratio")
    ax.set_ylabel("Noise ratio")
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300)
    plt.close()


def generate_reports(df: pd.DataFrame) -> None:
    summary = summarize_results(df)
    summary.to_csv(SUMMARY_CSV, index=False)
    make_latex_tables(summary)
    plot_constraint_ratio_effect(summary)
    plot_noise_ratio_effect(summary)
    plot_heatmap(summary, "csr_full_clean_mean", "csr_heatmap.png", "CSR under constraint quantity and noise")
    plot_heatmap(summary, "silhouette_mean", "silhouette_heatmap.png", "Silhouette under constraint quantity and noise")

# ===================== Main experiment =====================


def run_experiment() -> pd.DataFrame:
    all_rows: List[Dict[str, float | int | str]] = []

    for ds in DATASETS:
        ds_name = ds["name"]
        raw_path = ds["path"]
        ensure_default_graph(ds_name, raw_path)

        g = np.load(graph_path(ds_name), allow_pickle=True)
        full_ml = g["must_link_pairs"] if "must_link_pairs" in g.files else np.empty((0, 2), dtype=np.int64)
        full_cl = g["cannot_link_pairs"] if "cannot_link_pairs" in g.files else np.empty((0, 2), dtype=np.int64)

        print(
            f"\n===== {ds_name} | clean constraints: ML={len(full_ml)}, CL={len(full_cl)} ====="
        )

        for constraint_ratio in CONSTRAINT_RATIOS:
            for noise_ratio in NOISE_RATIOS:
                for repeat_id in range(REPEAT_TIMES):
                    seed = BASE_SEED + 10000 * repeat_id + int(constraint_ratio * 1000) + int(noise_ratio * 100)
                    print(
                        f"\n▶ {ds_name} | constraint={constraint_ratio:.0%} | "
                        f"noise={noise_ratio:.0%} | repeat={repeat_id}"
                    )

                    con = make_noisy_constraints(
                        full_ml=full_ml,
                        full_cl=full_cl,
                        constraint_ratio=constraint_ratio,
                        noise_ratio=noise_ratio,
                        seed=seed,
                    )

                    result = train_with_custom_constraints(
                        ds_name=ds_name,
                        ml_train=con["ml_train"],
                        cl_train=con["cl_train"],
                        seed=seed,
                        gamma2=DEFAULT_GAMMA2,
                    )

                    labels = np.asarray(result["cluster_pred"], dtype=np.int64)

                    # Main evaluation: full clean constraints.
                    full_rates = constraint_rates(labels, full_ml, full_cl)
                    # Auxiliary evaluation 1: only the clean observed constraints.
                    observed_rates = constraint_rates(
                        labels,
                        con["ml_clean_selected"],
                        con["cl_clean_selected"],
                    )
                    # Auxiliary evaluation 2: noisy training labels.
                    noisy_rates = constraint_rates(labels, con["ml_train"], con["cl_train"])

                    row = {
                        "dataset": ds_name,
                        "constraint_ratio": constraint_ratio,
                        "noise_ratio": noise_ratio,
                        "repeat": repeat_id,
                        "seed": seed,
                        "num_full_ml": int(len(full_ml)),
                        "num_full_cl": int(len(full_cl)),
                        "num_selected_ml": int(con["num_selected_ml"]),
                        "num_selected_cl": int(con["num_selected_cl"]),
                        "num_train_ml": int(con["num_train_ml"]),
                        "num_train_cl": int(con["num_train_cl"]),
                        "num_flipped": int(con["num_flipped"]),
                        "silhouette": float(result["silhouette"]),
                        "ch": float(result["ch"]),
                        "db": float(result["db"]),
                        "csr_full_clean": full_rates["csr"],
                        "ml_rate_full_clean": full_rates["ml_rate"],
                        "cl_rate_full_clean": full_rates["cl_rate"],
                        "csr_observed_clean": observed_rates["csr"],
                        "ml_rate_observed_clean": observed_rates["ml_rate"],
                        "cl_rate_observed_clean": observed_rates["cl_rate"],
                        "csr_noisy_train": noisy_rates["csr"],
                        "ml_rate_noisy_train": noisy_rates["ml_rate"],
                        "cl_rate_noisy_train": noisy_rates["cl_rate"],
                        "train_time_sec": float(result["train_time_sec"]),
                        "view_cf": float(result["view_cf"]),
                        "view_org": float(result["view_org"]),
                        "view_per": float(result["view_per"]),
                    }
                    all_rows.append(row)

                    archive_cluster_output(ds_name, constraint_ratio, noise_ratio, repeat_id, result)
                    pd.DataFrame(all_rows).to_csv(RAW_CSV, index=False)

                    del result
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    df.to_csv(RAW_CSV, index=False)
    generate_reports(df)
    return df


if __name__ == "__main__":
    final_df = run_experiment()
    print("\n✅ Constraint robustness experiment completed.")
    print(f"Raw results:     {RAW_CSV}")
    print(f"Summary results: {SUMMARY_CSV}")
    print(f"LaTeX tables:    {RATIO_TABLE_TEX}, {NOISE_TABLE_TEX}")
    print(f"Figures:         {FIGURE_DIR}")
