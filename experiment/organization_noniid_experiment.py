#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IID-like versus organization-aware Non-IID experiment for DMCHI.

Each client constructs its hyper-instances and selects multiple centroids
locally.  Only the selected centroid traces are merged at the server, where
the normal DMCHI graph construction and clustering stages are executed.

Run this file from the ``experiment`` directory.  Existing product/model
artifacts are backed up and restored after every dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.cluster import KMeans

# ``build_graph.py`` contains package-style imports although the experiment
# scripts are conventionally launched from this directory.  Make both the
# local modules and the parent ``experiment`` namespace resolvable.
SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import build_graph as graph
import getdata
import Hyper_Instance as hyper
import model as dmchi_model
from pm4py.objects.log.obj import EventLog
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.objects.log.importer.xes import importer as xes_importer


SEEDS = [42, 52, 62, 72, 82]
NUM_CLIENTS = 5
P = 5
KNN_NEIGHBORS = 3
MIN_SAMPLES = 3
MAX_AVG_DISTANCE = 1.5

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

OUT_DIR = Path("organization_noniid")
RUN_DIR = OUT_DIR / "runs"
FIG_DIR = Path("figures") / "organization_noniid"
PRODUCT_DIR = Path("product")
RESULT_DIR = Path("result")
for directory in (OUT_DIR, RUN_DIR, FIG_DIR, PRODUCT_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_path(path: str) -> str:
    candidates = [path, os.path.join("..", path), path.replace("../data", "../../data")]
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError(f"Dataset file not found. Tried: {candidates}")


def trace_id(trace, fallback: int) -> str:
    return str(trace.attributes.get("concept:name", trace.attributes.get("case:concept:name", fallback)))


def stable_hash(value: str, seed: int) -> int:
    raw = f"{seed}:{value}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def balanced_iid_partition(n: int, seed: int) -> List[np.ndarray]:
    """Random, size-balanced case-level partition (the IID-like control)."""
    order = np.random.default_rng(seed).permutation(n)
    return [np.sort(x).astype(np.int64) for x in np.array_split(order, NUM_CLIENTS)]


def dominant_resource(trace) -> str:
    values = [str(event.get("org:resource", "")).strip() for event in trace]
    values = [value for value in values if value and value.lower() not in {"none", "nan", "unknown"}]
    if values:
        return Counter(values).most_common(1)[0][0]
    groups = [str(event.get("org:group", "")).strip() for event in trace]
    groups = [value for value in groups if value]
    return Counter(groups).most_common(1)[0][0] if groups else "__unknown_organization__"


def organization_partition(traces: Sequence[object], seed: int) -> Tuple[List[np.ndarray], List[str]]:
    """Keep an organization/resource community intact, then balance client loads."""
    keys = [dominant_resource(trace) for trace in traces]
    grouped: Dict[str, List[int]] = {}
    for index, key in enumerate(keys):
        grouped.setdefault(key, []).append(index)

    # Large communities are placed first. Seeded hashes resolve ties reproducibly.
    groups = sorted(grouped.items(), key=lambda item: (-len(item[1]), stable_hash(item[0], seed)))
    buckets: List[List[int]] = [[] for _ in range(NUM_CLIENTS)]
    loads = [0] * NUM_CLIENTS
    for group_index, (_, indices) in enumerate(groups):
        if group_index < NUM_CLIENTS:
            client = group_index
        else:
            minimum = min(loads)
            candidates = [i for i, load in enumerate(loads) if load == minimum]
            client = candidates[stable_hash(str(group_index), seed) % len(candidates)]
        buckets[client].extend(indices)
        loads[client] += len(indices)

    # If fewer than five real organizations exist, split only the unknown group
    # as a documented fallback so every client can participate.
    empty = [i for i, bucket in enumerate(buckets) if not bucket]
    for client in empty:
        donor = int(np.argmax([len(bucket) for bucket in buckets]))
        movable = [i for i in buckets[donor] if keys[i] == "__unknown_organization__"]
        if not movable:
            raise ValueError(
                "Fewer organization communities than clients; cannot create five non-empty "
                "organization-disjoint clients without splitting a real community."
            )
        take = movable[::2] or movable[:1]
        buckets[donor] = [i for i in buckets[donor] if i not in set(take)]
        buckets[client].extend(take)

    return [np.array(sorted(bucket), dtype=np.int64) for bucket in buckets], keys


def activity_sequence(trace) -> Tuple[str, ...]:
    return tuple(str(event.get("concept:name", "")) for event in trace if event.get("concept:name") is not None)


def mean_pairwise_jsd(distributions: List[Counter]) -> float:
    vocabulary = sorted(set().union(*(set(counter) for counter in distributions)))
    if not vocabulary:
        return 0.0
    vectors = []
    for counter in distributions:
        vector = np.array([counter.get(token, 0) for token in vocabulary], dtype=float)
        vector = vector / max(vector.sum(), 1.0)
        vectors.append(vector)
    values = [
        float(jensenshannon(vectors[i], vectors[j], base=2.0) ** 2)
        for i in range(len(vectors)) for j in range(i + 1, len(vectors))
    ]
    return float(np.mean(values)) if values else 0.0


def partition_audit(traces: Sequence[object], clients: List[np.ndarray], org_keys: List[str]) -> Dict[str, float]:
    sizes = np.array([len(client) for client in clients], dtype=float)
    activity_counts, resource_counts = [], []
    for client in clients:
        acts, resources = Counter(), Counter()
        for index in client:
            trace = traces[int(index)]
            acts.update(activity_sequence(trace))
            resources.update([org_keys[int(index)]])
        activity_counts.append(acts)
        resource_counts.append(resources)
    return {
        "client_size_min": int(sizes.min()),
        "client_size_max": int(sizes.max()),
        "client_size_cv": float(sizes.std() / max(sizes.mean(), 1e-12)),
        "activity_jsd": mean_pairwise_jsd(activity_counts),
        "resource_jsd": mean_pairwise_jsd(resource_counts),
    }


def load_aligned_data(ds_name: str, raw_path: str):
    feature_path = PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"
    if not feature_path.exists():
        getdata.readfile(ds_name, raw_path)
    features = np.load(feature_path, allow_pickle=True)
    ids = [str(x) for x in features["real_ids"].tolist()]
    reduced = np.asarray(features["reduced"], dtype=np.float32)
    frequencies = [int(x) for x in features["frequencies"].tolist()]
    activities = features["activities"].tolist()

    log = xes_importer.apply(raw_path)
    by_id = {trace_id(trace, i): trace for i, trace in enumerate(log)}
    traces = [by_id.get(tid) for tid in ids]
    if any(trace is None for trace in traces):
        missing = [tid for tid, trace in zip(ids, traces) if trace is None][:5]
        raise RuntimeError(f"Cannot align feature rows with XES traces; examples: {missing}")
    return reduced, ids, frequencies, activities, traces, len(log)


def local_centroids(
    X: np.ndarray,
    ids: List[str],
    frequencies: List[int],
    activities: Sequence[object],
    clients: List[np.ndarray],
    seed: int,
) -> Dict[str, List[Tuple[str, int]]]:
    """Construct hyper-instances independently inside every client."""
    id2seq = {tid: seq for tid, seq in zip(ids, activities)}
    id2freq = {tid: freq for tid, freq in zip(ids, frequencies)}
    merged: Dict[str, List[Tuple[str, int]]] = {}
    next_cluster = 0

    for client_id, indices in enumerate(clients):
        Xi = X[indices]
        ko = min(hyper.get_adaptive_overcluster_num(len(indices)), len(indices))
        labels = KMeans(n_clusters=max(1, ko), random_state=seed + client_id, n_init="auto").fit_predict(Xi)
        local_clusters: Dict[str, List[Dict[str, int]]] = {}
        for cluster_id in range(max(1, ko)):
            local_positions = np.where(labels == cluster_id)[0]
            if len(local_positions) < MIN_SAMPLES:
                continue
            global_indices = indices[local_positions]
            center = Xi[local_positions].mean(axis=0, keepdims=True)
            avg_distance = float(np.linalg.norm(X[global_indices] - center, axis=1).mean())
            if avg_distance > MAX_AVG_DISTANCE:
                continue
            local_clusters[str(cluster_id)] = [
                {ids[int(index)]: frequencies[int(index)]} for index in global_indices
            ]

        selected = hyper.select_multi_centroids(local_clusters, P, 2, 50, id2seq, id2freq)
        for _, centroid_list in selected.items():
            if centroid_list:
                merged[f"client{client_id}_h{next_cluster}"] = centroid_list
                next_cluster += 1

    if len(merged) < dmchi_model.CLUSTER_NUM:
        raise RuntimeError(f"Only {len(merged)} valid local hyper-instances were generated.")
    return merged


def write_centroid_artifacts(ds_name: str, centroids, traces, raw_path: str) -> None:
    json_path = PRODUCT_DIR / f"centroids_result_{ds_name}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(centroids, handle, ensure_ascii=False, indent=2)
    selected = {str(item[0]) for values in centroids.values() for item in values}
    filtered = EventLog([trace for trace in traces if trace_id(trace, -1) in selected])
    xes_exporter.apply(filtered, str(PRODUCT_DIR / f"centroid_traces_{ds_name}.xes"))


def artifact_paths(ds_name: str) -> List[Path]:
    return [
        PRODUCT_DIR / f"centroids_result_{ds_name}.json",
        PRODUCT_DIR / f"centroid_traces_{ds_name}.xes",
        PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz",
        RESULT_DIR / f"cluster_result_{ds_name}.npz",
    ]


def backup_artifacts(ds_name: str) -> Dict[Path, Path | None]:
    backup_dir = OUT_DIR / "_backup" / ds_name
    backup_dir.mkdir(parents=True, exist_ok=True)
    mapping: Dict[Path, Path | None] = {}
    for path in artifact_paths(ds_name):
        if path.exists():
            backup = backup_dir / path.name
            shutil.copy2(path, backup)
            mapping[path] = backup
        else:
            mapping[path] = None
    return mapping


def restore_artifacts(mapping: Dict[Path, Path | None]) -> None:
    for path, backup in mapping.items():
        if backup is None:
            if path.exists():
                path.unlink()
        else:
            shutil.copy2(backup, path)


def run_once(ds_name: str, raw_path: str, mode: str, seed: int, loaded) -> Dict[str, object]:
    X, ids, frequencies, activities, traces, raw_trace_count = loaded
    org_keys = [dominant_resource(trace) for trace in traces]
    if mode == "IID-like":
        clients = balanced_iid_partition(len(ids), seed)
    elif mode == "Organization-aware Non-IID":
        clients, org_keys = organization_partition(traces, seed)
    else:
        raise ValueError(mode)

    audit = partition_audit(traces, clients, org_keys)
    started = time.perf_counter()
    centroids = local_centroids(X, ids, frequencies, activities, clients, seed)
    write_centroid_artifacts(ds_name, centroids, traces, raw_path)
    graph.KNN_NEIGHBORS = KNN_NEIGHBORS
    graph.DATASETS = [{"name": ds_name}]
    graph.build_global_vocabs()
    graph.build_multi_view_graph(ds_name)
    set_seed(seed)
    embedding, labels = dmchi_model.train_dataset(ds_name)
    elapsed = time.perf_counter() - started

    result = np.load(RESULT_DIR / f"cluster_result_{ds_name}.npz", allow_pickle=True)
    uploaded = sum(len(values) for values in centroids.values())
    row: Dict[str, object] = {
        "dataset": ds_name,
        "partition_mode": mode,
        "seed": seed,
        "num_clients": len(clients),
        "raw_traces": raw_trace_count,
        "valid_traces": len(ids),
        "organizations": len(set(org_keys)),
        "hyper_instances": len(centroids),
        "uploaded_traces": uploaded,
        "upload_ratio_trace": uploaded / max(raw_trace_count, 1) * 100.0,
        "silhouette": float(result["silhouette"]),
        "db": float(result["db"]),
        "csr": float(result["csr"]),
        "end_to_end_time_sec": elapsed,
        **audit,
    }
    archive = RUN_DIR / f"{ds_name}_{'iid' if mode == 'IID-like' else 'noniid'}_seed{seed}.npz"
    np.savez_compressed(archive, embedding=np.asarray(embedding), cluster_pred=np.asarray(labels))
    return row


def summarize(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "silhouette", "db", "csr", "upload_ratio_trace", "activity_jsd",
        "resource_jsd", "client_size_cv", "end_to_end_time_sec",
    ]
    grouped = raw.groupby(["dataset", "partition_mode"])[metrics].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join(x).rstrip("_") for x in grouped.columns]

    means = raw.groupby(["dataset", "partition_mode"])[metrics].mean().reset_index()
    iid = means[means.partition_mode == "IID-like"].set_index("dataset")
    noniid = means[means.partition_mode == "Organization-aware Non-IID"].set_index("dataset")
    common = iid.index.intersection(noniid.index)
    rows = []
    for dataset in common:
        a, b = iid.loc[dataset], noniid.loc[dataset]
        rows.append({
            "dataset": dataset,
            "silhouette_degradation_pct": (a.silhouette - b.silhouette) / max(abs(a.silhouette), 1e-12) * 100,
            "db_increase_pct": (b.db - a.db) / max(abs(a.db), 1e-12) * 100,
            "csr_degradation_pct": (a.csr - b.csr) / max(abs(a.csr), 1e-12) * 100,
            "upload_ratio_change_pct": (b.upload_ratio_trace - a.upload_ratio_trace) / max(abs(a.upload_ratio_trace), 1e-12) * 100,
        })
    return grouped, pd.DataFrame(rows)


def save_outputs(raw: pd.DataFrame) -> None:
    summary, robustness = summarize(raw)
    raw.to_csv(OUT_DIR / "iid_vs_organization_noniid_raw.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_DIR / "iid_vs_organization_noniid_summary.csv", index=False, encoding="utf-8-sig")
    robustness.to_csv(OUT_DIR / "iid_vs_organization_noniid_robustness.csv", index=False, encoding="utf-8-sig")

    table = summary[[
        "dataset", "partition_mode", "silhouette_mean", "silhouette_std", "db_mean", "db_std",
        "csr_mean", "csr_std", "upload_ratio_trace_mean", "upload_ratio_trace_std",
        "activity_jsd_mean", "resource_jsd_mean",
    ]]
    table.to_latex(
        OUT_DIR / "iid_vs_organization_noniid_table.tex", index=False, escape=False,
        float_format="%.4f", caption="DMCHI under IID-like and organization-aware Non-IID client partitions.",
        label="tab:dmchi_noniid",
    )

    mean = raw.groupby("partition_mode")[["silhouette", "db", "csr", "upload_ratio_trace"]].mean()
    plot_values = mean.copy()
    plot_values["db"] = 1.0 / (1.0 + plot_values["db"])
    ax = plot_values.rename(columns={"db": "1/(1+DB)"}).plot(kind="bar", figsize=(10, 5), rot=0)
    ax.set_ylabel("Average score / ratio")
    ax.set_title("DMCHI: IID-like vs organization-aware Non-IID")
    ax.figure.tight_layout()
    ax.figure.savefig(FIG_DIR / "iid_vs_organization_noniid.png", dpi=300)
    plt.close(ax.figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare DMCHI under IID-like and organization-aware Non-IID partitions."
    )
    parser.add_argument(
        "--datasets", default=",".join(item["name"] for item in DATASETS),
        help="Comma-separated dataset names (default: Dataset1,...,Dataset6).",
    )
    parser.add_argument(
        "--seeds", default=",".join(map(str, SEEDS)),
        help="Comma-separated repeat seeds.",
    )
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--p", type=int, default=P, help="Centroids per local hyper-instance.")
    parser.add_argument("--kn", type=int, default=KNN_NEIGHBORS, help="Server graph KNN size.")
    return parser.parse_args()


def main() -> None:
    global NUM_CLIENTS, P, KNN_NEIGHBORS
    args = parse_args()
    if args.num_clients < 2:
        raise ValueError("--num-clients must be at least 2")
    if args.p < 1 or args.kn < 1:
        raise ValueError("--p and --kn must be positive")
    NUM_CLIENTS, P, KNN_NEIGHBORS = args.num_clients, args.p, args.kn
    selected_names = {name.strip() for name in args.datasets.split(",") if name.strip()}
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    selected = [dataset for dataset in DATASETS if dataset["name"] in selected_names]
    unknown = selected_names - {dataset["name"] for dataset in selected}
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    if not seeds:
        raise ValueError("At least one seed is required")

    rows: List[Dict[str, object]] = []
    for dataset in selected:
        ds_name = dataset["name"]
        try:
            raw_path = resolve_path(dataset["path"])
        except FileNotFoundError as error:
            print(f"Skipping {ds_name}: {error}")
            continue
        print(f"\n{'=' * 88}\nLoading {ds_name}\n{'=' * 88}")
        loaded = load_aligned_data(ds_name, raw_path)
        backup = backup_artifacts(ds_name)
        try:
            for seed in seeds:
                for mode in ("IID-like", "Organization-aware Non-IID"):
                    print(f"\n--- {ds_name} | {mode} | seed={seed} ---")
                    try:
                        row = run_once(ds_name, raw_path, mode, seed, loaded)
                        rows.append(row)
                        print(
                            f"Sil={row['silhouette']:.4f}, DB={row['db']:.4f}, CSR={row['csr']:.4f}, "
                            f"Upload={row['upload_ratio_trace']:.4f}%, activity-JSD={row['activity_jsd']:.4f}"
                        )
                    except Exception as error:
                        print(f"FAILED: {error}")
                    pd.DataFrame(rows).to_csv(OUT_DIR / "iid_vs_organization_noniid_partial.csv", index=False, encoding="utf-8-sig")
        finally:
            restore_artifacts(backup)

    if not rows:
        raise RuntimeError("No IID/Non-IID results were generated.")
    save_outputs(pd.DataFrame(rows))
    print(f"\nCompleted. Results: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
