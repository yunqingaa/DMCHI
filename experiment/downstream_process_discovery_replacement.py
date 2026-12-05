#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Downstream process discovery quality after trace clustering.

This script evaluates whether trace clustering produces clearer and more
interpretable process models. For each clustering method, the raw event log is
split according to the obtained cluster labels, and an Inductive Miner model is
mined for each cluster sub-log. The resulting sub-models are evaluated by
fitness, precision, F1, and model complexity.

Implemented methods:
    1. Direct mining without clustering
    2. n-gram + KMeans
    3. Feature concatenation + KMeans
    4. Single-centroid DMCHI
    5. DMCHI

Outputs:
    downstream_discovery/downstream_discovery_raw.csv
    downstream_discovery/downstream_discovery_summary.csv
    downstream_discovery/downstream_discovery_average_table.tex
    downstream_discovery/downstream_discovery_dataset_table.tex
    figures/downstream_discovery/downstream_discovery_average_quality.png
    figures/downstream_discovery/downstream_discovery_complexity.png

Notes:
    - Raw logs are never uploaded for DMCHI; this script only uses raw logs after
      clustering for downstream process discovery evaluation, exactly as a
      process mining application would do after cluster labels are produced.
    - For very large logs, process discovery can be slow. You can set
      DISCOVERY_TRACE_CAP to an integer to evaluate on a deterministic sample.
      If you use a cap in the paper, report it explicitly.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import warnings
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.feature_extraction import FeatureHasher
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.obj import EventLog

# Project modules
import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
import model as dmchi_model

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
CLUSTER_NUM = 5
DEFAULT_KN = 3
NGRAM_RANGE = (1, 3)
HASH_DIM = 2048

# Process discovery on very large event logs can be expensive.
# Set to None for full-log evaluation. For exploratory runs, use e.g. 10000.
DISCOVERY_TRACE_CAP: Optional[int] = None

# Clusters smaller than this threshold are skipped for process discovery because
# conformance metrics on tiny sub-logs are unstable.
MIN_CLUSTER_TRACES = 3

# If True, re-run DMCHI pipelines for p=1 and p=5 to guarantee labels match the
# current code and current hyperparameter settings.
FORCE_REBUILD_DMCHI = True

DATASETS = [
    # {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    # {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    # {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    # {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    # {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

METHODS = [
    "Direct mining without clustering",
    "n-gram + KMeans",
    "Feature concatenation + KMeans",
    "Single-centroid DMCHI",
    "DMCHI",
]

OUT_DIR = "downstream_discovery"
FIG_DIR = os.path.join("figures", "downstream_discovery")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("product", exist_ok=True)
os.makedirs("result", exist_ok=True)

# =============================================================================
# General utilities
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def resolve_path(path: str) -> str:
    candidates = [
        path,
        os.path.join("..", path),
        os.path.join("..", "..", path),
        path.replace("../data", "../../data"),
        path.replace("../../data", "../data"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Dataset file not found. Tried: {candidates}")


def trace_id(trace, fallback: str = "") -> str:
    return str(trace.attributes.get("concept:name", trace.attributes.get("case:concept:name", fallback))).strip()


def trace_activities(trace) -> List[str]:
    return [str(e["concept:name"]) for e in trace if "concept:name" in e]


def count_events(log: EventLog) -> int:
    return int(sum(len(t) for t in log))


def load_event_log(path: str) -> EventLog:
    variant = xes_importer.Variants.ITERPARSE
    return xes_importer.apply(path, variant=variant)


def build_trace_index(log: EventLog) -> Dict[str, object]:
    idx: Dict[str, object] = {}
    for i, tr in enumerate(log):
        tid = trace_id(tr, fallback=f"trace_{i}")
        if tid not in idx:
            idx[tid] = tr
    return idx


def make_sublog(trace_ids: Sequence[str], trace_index: Dict[str, object]) -> EventLog:
    sublog = EventLog()
    for tid in trace_ids:
        tr = trace_index.get(str(tid))
        if tr is not None:
            # Use deepcopy to avoid side effects in pm4py discovery/conformance.
            sublog.append(copy.deepcopy(tr))
    return sublog


def deterministic_sample_ids(trace_ids: Sequence[str], labels: Optional[Dict[str, int]] = None, cap: Optional[int] = None) -> List[str]:
    """Deterministically sample trace IDs, optionally stratified by cluster labels."""
    ids = [str(x) for x in trace_ids]
    if cap is None or len(ids) <= cap:
        return ids
    rng = np.random.default_rng(SEED)
    if labels is None:
        chosen = rng.choice(ids, size=cap, replace=False)
        return sorted(map(str, chosen))

    by_label: Dict[int, List[str]] = defaultdict(list)
    for tid in ids:
        if tid in labels:
            by_label[int(labels[tid])].append(tid)
    if not by_label:
        chosen = rng.choice(ids, size=cap, replace=False)
        return sorted(map(str, chosen))

    sampled: List[str] = []
    total = sum(len(v) for v in by_label.values())
    for lab, group in by_label.items():
        quota = max(1, int(round(cap * len(group) / total)))
        quota = min(quota, len(group))
        sampled.extend(rng.choice(group, size=quota, replace=False).tolist())
    if len(sampled) > cap:
        sampled = rng.choice(sampled, size=cap, replace=False).tolist()
    elif len(sampled) < cap:
        remain = sorted(set(ids) - set(sampled))
        if remain:
            extra = rng.choice(remain, size=min(cap - len(sampled), len(remain)), replace=False).tolist()
            sampled.extend(extra)
    return sorted(map(str, sampled))


def choose_kmeans(n_samples: int, n_clusters: int = CLUSTER_NUM):
    k = min(n_clusters, max(1, n_samples))
    if n_samples > 20000:
        return MiniBatchKMeans(n_clusters=k, random_state=SEED, batch_size=4096, n_init="auto")
    return KMeans(n_clusters=k, random_state=SEED, n_init="auto")

# =============================================================================
# Feature-based clustering labels
# =============================================================================

def ngram_tokens(acts: List[str], n_range: Tuple[int, int] = NGRAM_RANGE) -> Dict[str, int]:
    cnt: Dict[str, int] = {}
    for n in range(n_range[0], n_range[1] + 1):
        if len(acts) >= n:
            for i in range(len(acts) - n + 1):
                tok = "__".join(acts[i : i + n])
                cnt[tok] = cnt.get(tok, 0) + 1
    return cnt


def labels_ngram_kmeans(valid_ids: Sequence[str], trace_index: Dict[str, object]) -> Dict[str, int]:
    docs = []
    ids = []
    for tid in valid_ids:
        tr = trace_index.get(str(tid))
        if tr is None:
            continue
        docs.append(ngram_tokens(trace_activities(tr)))
        ids.append(str(tid))
    if not docs:
        return {}
    hasher = FeatureHasher(n_features=HASH_DIM, input_type="dict", alternate_sign=False)
    X = hasher.transform(docs)
    X = StandardScaler(with_mean=False).fit_transform(X)
    km = choose_kmeans(X.shape[0], CLUSTER_NUM)
    y = km.fit_predict(X)
    return {tid: int(lbl) for tid, lbl in zip(ids, y)}


def labels_feature_concat_kmeans(ds_name: str, valid_ids: Sequence[str]) -> Dict[str, int]:
    feature_path = f"product/multi_view_features_{ds_name}.npz"
    arr = np.load(feature_path, allow_pickle=True)
    F = np.asarray(arr["reduced"], dtype=np.float32)
    ids = [str(x) for x in arr["real_ids"].tolist()]
    # Align to valid_ids explicitly.
    id_to_row = {tid: i for i, tid in enumerate(ids)}
    rows = [id_to_row[str(tid)] for tid in valid_ids if str(tid) in id_to_row]
    aligned_ids = [str(tid) for tid in valid_ids if str(tid) in id_to_row]
    X = F[rows]
    if len(aligned_ids) == 0:
        return {}
    km = choose_kmeans(X.shape[0], CLUSTER_NUM)
    y = km.fit_predict(X)
    return {tid: int(lbl) for tid, lbl in zip(aligned_ids, y)}

# =============================================================================
# DMCHI trace-level label mapping
# =============================================================================

def load_clusters_variants(ds_name: str) -> Dict[str, List[str]]:
    path = f"product/clusters_variants_{ds_name}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run hyper-instance generation first.")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cid_to_members: Dict[str, List[str]] = {}
    for cid, items in raw.items():
        members: List[str] = []
        for d in items:
            if isinstance(d, dict) and d:
                members.append(str(next(iter(d.keys()))).strip())
        cid_to_members[str(cid)] = members
    return cid_to_members


def map_hyper_labels_to_trace_labels(ds_name: str, cluster_pred: np.ndarray) -> Dict[str, int]:
    """Map hyper-instance/node labels back to raw trace IDs via valid local subclusters."""
    cid_members = load_clusters_variants(ds_name)
    # JSON insertion order is the same order used in build_graph.build_hyper_instances.
    cids = list(cid_members.keys())
    labels: Dict[str, int] = {}
    n = min(len(cids), len(cluster_pred))
    for node_idx in range(n):
        cid = cids[node_idx]
        lab = int(cluster_pred[node_idx])
        for tid in cid_members[cid]:
            labels[str(tid)] = lab
    return labels


def run_dmchi_variant_and_get_trace_labels(ds_name: str, raw_path: str, p: int) -> Dict[str, int]:
    """Run p=1 or p=5 DMCHI pipeline and return trace-level labels."""
    print(f"\n--- Running DMCHI variant for downstream discovery: {ds_name}, p={p} ---")
    hyper.run_centroid_pipeline(dataset_name=ds_name, RAW_XES_PATH=raw_path, K=p)
    graph.KNN_NEIGHBORS = DEFAULT_KN
    graph.build_multi_view_graph(ds_name)
    _, cluster_pred = dmchi_model.train_dataset(ds_name)
    trace_labels = map_hyper_labels_to_trace_labels(ds_name, np.asarray(cluster_pred))
    # Save a copy so subsequent variants do not overwrite the mapping.
    out_json = os.path.join(OUT_DIR, f"trace_labels_{ds_name}_p{p}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(trace_labels, f, ensure_ascii=False, indent=2)
    return trace_labels

# =============================================================================
# Process discovery and conformance evaluation
# =============================================================================

def discover_petri_net_inductive_safe(log: EventLog):
    """Return (net, initial_marking, final_marking) using PM4Py Inductive Miner."""
    # Prefer high-level API if available.
    try:
        import pm4py
        return pm4py.discover_petri_net_inductive(log)
    except Exception:
        pass
    from pm4py.algo.discovery.inductive import algorithm as inductive_miner
    try:
        return inductive_miner.apply(log)
    except TypeError:
        # Some pm4py versions require variant explicitly.
        return inductive_miner.apply(log, variant=inductive_miner.Variants.IM)


def replay_fitness_safe(log: EventLog, net, im, fm) -> float:
    try:
        import pm4py
        res = pm4py.fitness_token_based_replay(log, net, im, fm)
        if isinstance(res, dict):
            return float(res.get("log_fitness", res.get("averageFitness", np.nan)))
        return float(res)
    except Exception:
        pass
    try:
        from pm4py.algo.evaluation.replay_fitness import algorithm as replay_fitness
        res = replay_fitness.apply(log, net, im, fm, variant=replay_fitness.Variants.TOKEN_BASED)
        return float(res.get("log_fitness", res.get("averageFitness", np.nan)))
    except Exception as exc:
        warnings.warn(f"Fitness evaluation failed: {exc}")
        return np.nan


def precision_safe(log: EventLog, net, im, fm) -> float:
    try:
        import pm4py
        return float(pm4py.precision_token_based_replay(log, net, im, fm))
    except Exception:
        pass
    try:
        from pm4py.algo.evaluation.precision import algorithm as precision_evaluator
        # Most pm4py versions support ETConformance token precision.
        return float(precision_evaluator.apply(log, net, im, fm, variant=precision_evaluator.Variants.ETCONFORMANCE_TOKEN))
    except Exception as exc:
        warnings.warn(f"Precision evaluation failed: {exc}")
        return np.nan


def petri_net_complexity(net) -> Dict[str, int]:
    places = len(getattr(net, "places", []))
    transitions = len(getattr(net, "transitions", []))
    arcs = len(getattr(net, "arcs", []))
    visible_transitions = 0
    for t in getattr(net, "transitions", []):
        if getattr(t, "label", None) is not None:
            visible_transitions += 1
    return {
        "places": int(places),
        "transitions": int(transitions),
        "visible_transitions": int(visible_transitions),
        "arcs": int(arcs),
        "complexity": int(places + transitions + arcs),
    }


def f1_from_fit_prec(fitness: float, precision: float) -> float:
    if np.isnan(fitness) or np.isnan(precision) or (fitness + precision) <= 0:
        return np.nan
    return float(2 * fitness * precision / (fitness + precision))


def evaluate_one_log(log: EventLog) -> Dict[str, float]:
    if len(log) < MIN_CLUSTER_TRACES:
        return {
            "fitness": np.nan,
            "precision": np.nan,
            "f1": np.nan,
            "places": np.nan,
            "transitions": np.nan,
            "visible_transitions": np.nan,
            "arcs": np.nan,
            "complexity": np.nan,
            "discovery_time_sec": 0.0,
        }
    start = time.perf_counter()
    try:
        net, im, fm = discover_petri_net_inductive_safe(log)
        comp = petri_net_complexity(net)
        fit = replay_fitness_safe(log, net, im, fm)
        prec = precision_safe(log, net, im, fm)
        f1 = f1_from_fit_prec(fit, prec)
        elapsed = time.perf_counter() - start
        return {
            "fitness": fit,
            "precision": prec,
            "f1": f1,
            **comp,
            "discovery_time_sec": float(elapsed),
        }
    except Exception as exc:
        warnings.warn(f"Process discovery failed on sublog with {len(log)} traces: {exc}")
        elapsed = time.perf_counter() - start
        return {
            "fitness": np.nan,
            "precision": np.nan,
            "f1": np.nan,
            "places": np.nan,
            "transitions": np.nan,
            "visible_transitions": np.nan,
            "arcs": np.nan,
            "complexity": np.nan,
            "discovery_time_sec": float(elapsed),
        }


def evaluate_method_process_discovery(
    ds_name: str,
    method: str,
    trace_ids: Sequence[str],
    trace_index: Dict[str, object],
    labels: Optional[Dict[str, int]],
    direct_complexity: Optional[float] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Evaluate a method and return cluster-level rows plus dataset-level summary."""
    if labels is None:
        labels = {str(tid): 0 for tid in trace_ids}
    eval_ids = [str(tid) for tid in trace_ids if str(tid) in labels]
    eval_ids = deterministic_sample_ids(eval_ids, labels, DISCOVERY_TRACE_CAP)

    label_to_ids: Dict[int, List[str]] = defaultdict(list)
    for tid in eval_ids:
        label_to_ids[int(labels[tid])].append(tid)

    raw_rows: List[Dict[str, object]] = []
    total_traces = 0
    total_events = 0
    total_discovery_time = 0.0
    weighted = defaultdict(float)
    valid_weight = defaultdict(float)
    complexities: List[float] = []

    for lab in sorted(label_to_ids.keys()):
        ids = label_to_ids[lab]
        sublog = make_sublog(ids, trace_index)
        n_traces = len(sublog)
        n_events = count_events(sublog)
        metrics = evaluate_one_log(sublog)
        row = {
            "dataset": ds_name,
            "method": method,
            "cluster": lab,
            "n_traces": n_traces,
            "n_events": n_events,
            **metrics,
        }
        raw_rows.append(row)
        total_traces += n_traces
        total_events += n_events
        total_discovery_time += float(metrics.get("discovery_time_sec", 0.0))
        weight = n_traces
        for key in ["fitness", "precision", "f1", "complexity", "places", "transitions", "visible_transitions", "arcs"]:
            val = metrics.get(key, np.nan)
            if val is not None and not pd.isna(val):
                weighted[key] += float(val) * weight
                valid_weight[key] += weight
        if not pd.isna(metrics.get("complexity", np.nan)):
            complexities.append(float(metrics["complexity"]))

    summary: Dict[str, object] = {
        "dataset": ds_name,
        "method": method,
        "num_clusters": len(label_to_ids),
        "n_traces": total_traces,
        "n_events": total_events,
        "coverage_ratio": total_traces / max(1, len(trace_ids)),
        "discovery_time_sec": total_discovery_time,
    }
    for key in ["fitness", "precision", "f1", "complexity", "places", "transitions", "visible_transitions", "arcs"]:
        summary[key] = weighted[key] / valid_weight[key] if valid_weight[key] > 0 else np.nan
    summary["total_complexity"] = float(np.nansum(complexities)) if complexities else np.nan
    if direct_complexity is None or pd.isna(direct_complexity) or direct_complexity <= 0 or method == "Direct mining without clustering":
        summary["complexity_reduction_pct"] = np.nan
    else:
        summary["complexity_reduction_pct"] = float((direct_complexity - summary["complexity"]) / direct_complexity * 100.0)
    return raw_rows, summary

# =============================================================================
# Reporting
# =============================================================================

def format_mean_std(mean: float, std: float, decimals: int = 3) -> str:
    if pd.isna(mean):
        return "--"
    if pd.isna(std) or abs(std) < 1e-12:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f}$\\pm${std:.{decimals}f}"


def write_latex_tables(summary_df: pd.DataFrame) -> None:
    method_order = METHODS
    # Average table over datasets.
    agg = summary_df.groupby("method").agg(
        fitness_mean=("fitness", "mean"), fitness_std=("fitness", "std"),
        precision_mean=("precision", "mean"), precision_std=("precision", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        complexity_mean=("complexity", "mean"), complexity_std=("complexity", "std"),
        reduction_mean=("complexity_reduction_pct", "mean"), reduction_std=("complexity_reduction_pct", "std"),
    ).reset_index()
    agg["method"] = pd.Categorical(agg["method"], categories=method_order, ordered=True)
    agg = agg.sort_values("method")

    avg_tex = os.path.join(OUT_DIR, "downstream_discovery_average_table.tex")
    with open(avg_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Downstream process discovery quality after trace clustering. Results are averaged over datasets.}\n")
        f.write("\\label{tab:downstream_discovery_avg}\n")
        f.write("\\resizebox{\\textwidth}{!}{\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\toprule\n")
        f.write("Method & Fitness $\\uparrow$ & Precision $\\uparrow$ & F1 $\\uparrow$ & Complexity $\\downarrow$ & Complexity reduction (\\%) $\\uparrow$ \\\\\n")
        f.write("\\midrule\n")
        for _, r in agg.iterrows():
            red = "--" if pd.isna(r["reduction_mean"]) else format_mean_std(r["reduction_mean"], r["reduction_std"], 2)
            f.write(
                f"{r['method']} & "
                f"{format_mean_std(r['fitness_mean'], r['fitness_std'], 3)} & "
                f"{format_mean_std(r['precision_mean'], r['precision_std'], 3)} & "
                f"{format_mean_std(r['f1_mean'], r['f1_std'], 3)} & "
                f"{format_mean_std(r['complexity_mean'], r['complexity_std'], 1)} & "
                f"{red} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("}\n")
        f.write("\\end{table*}\n")

    # Dataset-level table.
    ds_tex = os.path.join(OUT_DIR, "downstream_discovery_dataset_table.tex")
    df = summary_df.copy()
    df["method"] = pd.Categorical(df["method"], categories=method_order, ordered=True)
    df = df.sort_values(["dataset", "method"])
    with open(ds_tex, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Dataset-level downstream process discovery quality after trace clustering.}\n")
        f.write("\\label{tab:downstream_discovery_dataset}\n")
        f.write("\\scriptsize\n")
        f.write("\\resizebox{\\textwidth}{!}{\n")
        f.write("\\begin{tabular}{llrrrrr}\n")
        f.write("\\toprule\n")
        f.write("Dataset & Method & Fitness $\\uparrow$ & Precision $\\uparrow$ & F1 $\\uparrow$ & Complexity $\\downarrow$ & Reduction (\\%) $\\uparrow$ \\\\\n")
        f.write("\\midrule\n")
        prev_ds = None
        for _, r in df.iterrows():
            if prev_ds is not None and r["dataset"] != prev_ds:
                f.write("\\midrule\n")
            red = "--" if pd.isna(r["complexity_reduction_pct"]) else f"{r['complexity_reduction_pct']:.2f}"
            f.write(
                f"{r['dataset']} & {r['method']} & "
                f"{r['fitness']:.3f} & {r['precision']:.3f} & {r['f1']:.3f} & "
                f"{r['complexity']:.1f} & {red} \\\\\n"
            )
            prev_ds = r["dataset"]
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("}\n")
        f.write("\\end{table*}\n")


def make_figures(summary_df: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        warnings.warn(f"Matplotlib is unavailable; skip figures: {exc}")
        return

    method_order = METHODS
    agg = summary_df.groupby("method")[["fitness", "precision", "f1", "complexity", "complexity_reduction_pct"]].mean()
    agg = agg.reindex(method_order)

    # Quality metrics
    q = agg[["fitness", "precision", "f1"]]
    ax = q.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Downstream process discovery quality")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "downstream_discovery_average_quality.png"), dpi=300)
    plt.close()

    # Complexity
    c = agg[["complexity", "complexity_reduction_pct"]].copy()
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(np.arange(len(c)), c["complexity"].values)
    ax1.set_ylabel("Average model complexity")
    ax1.set_xticks(np.arange(len(c)))
    ax1.set_xticklabels(c.index.tolist(), rotation=25, ha="right")
    ax1.grid(axis="y", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(np.arange(len(c)), c["complexity_reduction_pct"].values, marker="o")
    ax2.set_ylabel("Complexity reduction (%)")
    ax1.set_title("Downstream model complexity")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "downstream_discovery_complexity.png"), dpi=300)
    plt.close()

# =============================================================================
# Main experiment
# =============================================================================

def run_dataset(ds: Dict[str, str]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    ds_name = ds["name"]
    raw_path = resolve_path(ds["path"])
    print("\n" + "=" * 90)
    print(f"Downstream process discovery evaluation: {ds_name}")
    print("=" * 90)

    # Step 1: Load raw log and extract/create the valid feature universe.
    raw_log = load_event_log(raw_path)
    trace_index = build_trace_index(raw_log)
    F, valid_ids_raw = data.readfile(ds_name, raw_path)
    valid_ids = [str(x) for x in valid_ids_raw if str(x) in trace_index]
    print(f"Valid trace universe for downstream evaluation: {len(valid_ids)} traces")

    # Step 2: Compute trace-level labels for all methods.
    method_labels: Dict[str, Optional[Dict[str, int]]] = {}
    method_labels["Direct mining without clustering"] = {tid: 0 for tid in valid_ids}
    method_labels["n-gram + KMeans"] = labels_ngram_kmeans(valid_ids, trace_index)
    method_labels["Feature concatenation + KMeans"] = labels_feature_concat_kmeans(ds_name, valid_ids)

    # DMCHI variants. These generate clusters_variants and cluster_result files.
    if FORCE_REBUILD_DMCHI:
        method_labels["Single-centroid DMCHI"] = run_dmchi_variant_and_get_trace_labels(ds_name, raw_path, p=1)
        method_labels["DMCHI"] = run_dmchi_variant_and_get_trace_labels(ds_name, raw_path, p=5)
    else:
        # Use cached mappings if available; otherwise rebuild.
        for name, p in [("Single-centroid DMCHI", 1), ("DMCHI", 5)]:
            path = os.path.join(OUT_DIR, f"trace_labels_{ds_name}_p{p}.json")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    method_labels[name] = {str(k): int(v) for k, v in json.load(f).items()}
            else:
                method_labels[name] = run_dmchi_variant_and_get_trace_labels(ds_name, raw_path, p=p)

    # Step 3: Restrict all methods to the same trace IDs covered by DMCHI.
    dmchi_ids = set(method_labels["DMCHI"].keys()) if method_labels.get("DMCHI") else set(valid_ids)
    analysis_ids = [tid for tid in valid_ids if tid in dmchi_ids]
    if not analysis_ids:
        analysis_ids = valid_ids
    print(f"Common trace universe covered by DMCHI: {len(analysis_ids)} traces")

    # Step 4: Direct mining first, used as complexity reference.
    raw_rows_all: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    direct_raw, direct_summary = evaluate_method_process_discovery(
        ds_name,
        "Direct mining without clustering",
        analysis_ids,
        trace_index,
        method_labels["Direct mining without clustering"],
        direct_complexity=None,
    )
    direct_complexity = direct_summary.get("complexity", np.nan)
    raw_rows_all.extend(direct_raw)
    summary_rows.append(direct_summary)

    # Step 5: Evaluate clustered methods.
    for method in METHODS:
        if method == "Direct mining without clustering":
            continue
        labels = method_labels.get(method)
        if not labels:
            warnings.warn(f"No labels for {ds_name} - {method}; skip.")
            continue
        raw_rows, summary = evaluate_method_process_discovery(
            ds_name,
            method,
            analysis_ids,
            trace_index,
            labels,
            direct_complexity=direct_complexity,
        )
        raw_rows_all.extend(raw_rows)
        summary_rows.append(summary)

    return raw_rows_all, summary_rows


def main() -> None:
    set_seed(SEED)
    all_raw: List[Dict[str, object]] = []
    all_summary: List[Dict[str, object]] = []
    for ds in DATASETS:
        try:
            raw_rows, summary_rows = run_dataset(ds)
            all_raw.extend(raw_rows)
            all_summary.extend(summary_rows)
        except Exception as exc:
            warnings.warn(f"Dataset {ds['name']} failed: {exc}")

    raw_df = pd.DataFrame(all_raw)
    summary_df = pd.DataFrame(all_summary)
    raw_path = os.path.join(OUT_DIR, "downstream_discovery_raw.csv")
    summary_path = os.path.join(OUT_DIR, "downstream_discovery_summary.csv")
    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved cluster-level results: {raw_path}")
    print(f"Saved dataset-level summary: {summary_path}")

    if not summary_df.empty:
        write_latex_tables(summary_df)
        make_figures(summary_df)
        print(f"Saved LaTeX tables and figures under {OUT_DIR}/ and {FIG_DIR}/")


if __name__ == "__main__":
    main()
