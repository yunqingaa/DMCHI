#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distributed / federated clustering baselines for DMCHI.

This script complements baseline_e2e_experiment_replacement.py with true
communication-aware distributed baselines:

    1. Local KMeans + Global KMeans
    2. FedKMeans
    3. FedAE + KMeans
    4. FedDEC
    5. Prototype-based distributed clustering
    6. DMCHI

Timing is end-to-end: raw event-log input -> final server-side cluster labels.
For the distributed baselines, the event log is partitioned into virtual clients
by a deterministic hash of trace IDs. If your data already have true client IDs,
replace split_clients() with a partitioning function based on the real client ID.

Outputs:
    distributed_federated/distributed_federated_raw_results.csv
    distributed_federated/distributed_federated_summary.csv
    distributed_federated/distributed_federated_table.tex
    distributed_federated/distributed_federated_dataset_table.tex
    figures/distributed_federated/distributed_federated_average.png
    figures/distributed_federated/distributed_federated_time_breakdown.png

Requirements:
    This script should be placed in the same directory as:
        getdata.py, Hyper_Instance.py, build_graph.py, model.py,
        baseline_e2e_experiment_replacement.py
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import StandardScaler

import getdata as data
import Hyper_Instance as hyper
import baseline_experiment_replacement as base

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
CLUSTER_NUM = 5
NUM_CLIENTS = 5
LOCAL_PROTOTYPES_PER_CLIENT = 20
FED_ROUNDS = 8
FED_LOCAL_EPOCHS = 1
FED_BATCH_SIZE = 2048
MAX_LOCAL_TRAIN_SAMPLES = 20000
DEFAULT_P = 5
DEFAULT_KN = 3
MAX_METRIC_SAMPLES = 5000

RUN_METHODS = [
    "Local KMeans + Global KMeans",
    "FedKMeans",
    "FedAE + KMeans",
    "FedDEC",
    "Prototype-based distributed clustering",
    "DMCHI",
]

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

OUT_DIR = "distributed_federated"
FIG_DIR = os.path.join("figures", "distributed_federated")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# Data containers
# =============================================================================

@dataclass
class FeatureState:
    dataset: str
    raw_path: str
    X: np.ndarray
    ids: List[str]
    traces: List[object]
    metas: List[Dict[str, object]]
    clients: List[np.ndarray]
    raw_traces: int
    raw_events: int
    feature_time_sec: float


@dataclass
class DistResult:
    dataset: str
    method: str
    silhouette: float
    db: float
    csr: float
    ml_rate: float
    cl_rate: float
    num_ml: int
    num_cl: int
    raw_traces: int
    uploaded_units: int
    upload_ratio_trace: float
    upload_ratio_bytes: float
    communication_rounds: int
    feature_time_sec: float
    local_time_sec: float
    aggregation_time_sec: float
    training_time_sec: float
    clustering_time_sec: float
    end_to_end_time_sec: float

    def as_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()

# =============================================================================
# General utilities
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def choose_clusterer(n_samples: int, n_clusters: int = CLUSTER_NUM):
    n_clusters = max(1, min(n_clusters, n_samples))
    if n_samples > 20000:
        return MiniBatchKMeans(n_clusters=n_clusters, random_state=SEED, batch_size=4096, n_init="auto")
    return KMeans(n_clusters=n_clusters, random_state=SEED, n_init="auto")


def stable_hash_int(s: str) -> int:
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)


def trace_id(trace, idx: int) -> str:
    return str(trace.attributes.get("concept:name", trace.attributes.get("case:concept:name", f"unknown_{idx}")))


def count_events(log) -> int:
    return int(sum(len(t) for t in log))


def valid_trace_filter(trace) -> bool:
    acts = [e.get("concept:name") for e in trace if "concept:name" in e]
    ts = [e.get("time:timestamp", None) for e in trace if e.get("time:timestamp", None) is not None]
    return len(acts) > 0 and len(ts) > 1


def split_clients(ids: Sequence[str], n_clients: int = NUM_CLIENTS) -> List[np.ndarray]:
    """
    Deterministic virtual-client split. Replace this function if real client IDs
    are available, e.g., by assigning traces according to source system or owner.
    """
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    for i, tid in enumerate(ids):
        buckets[stable_hash_int(tid) % n_clients].append(i)

    # Avoid empty clients for small logs.
    empty = [i for i, b in enumerate(buckets) if len(b) == 0]
    if empty:
        all_idx = list(range(len(ids)))
        for e, idx in zip(empty, all_idx):
            buckets[e].append(idx)

    return [np.array(sorted(b), dtype=np.int64) for b in buckets if len(b) > 0]


def load_feature_state(ds_name: str, raw_path: str) -> FeatureState:
    """Raw XES -> valid feature matrix + trace metadata + virtual client split."""
    base.reset_intermediate_files(ds_name, remove_features=True)
    start_feat = time.perf_counter()

    data.readfile(ds_name, raw_path)
    feat_path = os.path.join("product", f"multi_view_features_{ds_name}.npz")
    d = np.load(feat_path, allow_pickle=True)
    X = np.asarray(d["reduced"], dtype=np.float32)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    ids = [str(x) for x in d["real_ids"].tolist()]

    # Load raw log again to construct metadata for rule-consistency evaluation.
    # This is deliberately counted as part of feature_time_sec because it is part
    # of the end-to-end pipeline required by the distributed baselines.
    log = base.load_raw_log_from_path(raw_path)
    raw_events = count_events(log)
    trace_by_id = {trace_id(t, i): t for i, t in enumerate(log)}

    valid_traces_by_order = [t for t in log if valid_trace_filter(t)]
    traces: List[object] = []
    for i, tid in enumerate(ids):
        tr = trace_by_id.get(tid)
        if tr is None and i < len(valid_traces_by_order):
            tr = valid_traces_by_order[i]
        if tr is None:
            raise RuntimeError(f"Could not align valid trace id {tid} in {ds_name}.")
        traces.append(tr)

    metas = [hyper.extract_business_meta(t, ds_name) for t in traces]
    clients = split_clients(ids, NUM_CLIENTS)
    feature_time = time.perf_counter() - start_feat

    return FeatureState(
        dataset=ds_name,
        raw_path=raw_path,
        X=X,
        ids=ids,
        traces=traces,
        metas=metas,
        clients=clients,
        raw_traces=int(X.shape[0]),
        raw_events=raw_events,
        feature_time_sec=feature_time,
    )


def safe_metric_features(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    n = len(labels)
    if n <= MAX_METRIC_SAMPLES:
        return X, labels
    rng = np.random.default_rng(SEED)
    idx = rng.choice(np.arange(n), size=MAX_METRIC_SAMPLES, replace=False)
    idx.sort()
    return X[idx], labels[idx]


def compute_metrics(X: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    labels = np.asarray(labels)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return np.nan, np.nan
    X_eval, y_eval = safe_metric_features(np.asarray(X), labels)
    if len(np.unique(y_eval)) < 2:
        return np.nan, np.nan
    try:
        sil = float(base.silhouette_score(X_eval, y_eval))
    except Exception:
        sil = np.nan
    try:
        db = float(base.davies_bouldin_score(X_eval, y_eval))
    except Exception:
        db = np.nan
    return sil, db


def nearest_center_labels(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    if len(centers) == 0:
        return np.zeros(X.shape[0], dtype=np.int64)
    return pairwise_distances_argmin(X, centers).astype(np.int64)


def local_k_for_client(n: int) -> int:
    if n <= 1:
        return 1
    return int(max(CLUSTER_NUM, min(LOCAL_PROTOTYPES_PER_CLIENT, n)))


def fit_local_prototypes(X: np.ndarray, clients: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Run local KMeans on each client and return centers + member indices."""
    centers: List[np.ndarray] = []
    members: List[np.ndarray] = []
    client_ids: List[int] = []

    for cid, idx in enumerate(clients):
        Xi = X[idx]
        k = local_k_for_client(len(idx))
        if len(idx) <= k:
            local_labels = np.arange(len(idx), dtype=np.int64)
            local_centers = Xi.copy()
        else:
            km = choose_clusterer(len(idx), k)
            local_labels = km.fit_predict(Xi)
            local_centers = np.asarray(km.cluster_centers_, dtype=np.float32)

        for c in range(local_centers.shape[0]):
            mem = idx[np.where(local_labels == c)[0]]
            if len(mem) == 0:
                continue
            centers.append(local_centers[c])
            members.append(mem.astype(np.int64))
            client_ids.append(cid)

    return np.vstack(centers).astype(np.float32), members, np.array(client_ids, dtype=np.int64)


def fit_local_medoids(X: np.ndarray, clients: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Prototype baseline: upload real representative traces nearest to local centers."""
    centers, members, client_ids = fit_local_prototypes(X, clients)
    medoid_vectors: List[np.ndarray] = []
    medoid_members: List[np.ndarray] = []
    new_client_ids: List[int] = []
    for center, mem, cid in zip(centers, members, client_ids):
        Xm = X[mem]
        nearest_local = pairwise_distances_argmin(center.reshape(1, -1), Xm)[0]
        medoid_idx = mem[nearest_local]
        medoid_vectors.append(X[medoid_idx])
        medoid_members.append(mem)
        new_client_ids.append(int(cid))
    return np.vstack(medoid_vectors).astype(np.float32), medoid_members, np.array(new_client_ids, dtype=np.int64)

# =============================================================================
# Prototype metadata and CSR
# =============================================================================

def duration_bucket(d: float) -> str:
    try:
        return base.graph.duration_bucket(float(d))
    except Exception:
        if d <= 0:
            return "unknown"
        if d < 24 * 3600:
            return "short"
        if d < 7 * 24 * 3600:
            return "medium"
        return "long"


def most_common(metas: List[Dict[str, object]], key: str, default: object = "unknown") -> object:
    vals = [m.get(key, default) for m in metas if m.get(key, default) not in [None, ""]]
    if not vals:
        return default
    return Counter(vals).most_common(1)[0][0]


def aggregate_proto_meta(all_metas: List[Dict[str, object]], members: np.ndarray, ds_name: str) -> Dict[str, object]:
    metas = [all_metas[int(i)] for i in members]
    main_path = most_common(metas, "path_signature", "")
    resource_union = set()
    for m in metas:
        resource_union.update(m.get("resource_set", []))
    out: Dict[str, object] = {
        "main_path": main_path,
        "resource_union": sorted(resource_union),
    }

    durations = [float(m.get("duration", 0.0)) for m in metas]
    avg_duration = float(np.mean(durations)) if durations else 0.0

    if ds_name == "Dataset1":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["offer_pattern"] = most_common(metas, "offer_pattern", "none")

    elif ds_name == "Dataset2":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["org_signature"] = most_common(metas, "org_signature", "unknown")
        out["duration_bucket"] = duration_bucket(avg_duration)

    elif ds_name == "Dataset3":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["offer_pattern"] = most_common(metas, "offer_pattern", "none")
        out["org_signature"] = most_common(metas, "org_signature", "unknown")
        out["rework_flag"] = most_common(metas, "rework_flag", 0)
        out["duration_bucket"] = duration_bucket(avg_duration)

    elif ds_name == "Dataset4":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["process_pattern"] = most_common(metas, "process_pattern", "none")
        out["org_signature"] = most_common(metas, "org_signature", "unknown")
        out["rework_flag"] = most_common(metas, "rework_flag", 0)
        out["duration_bucket"] = duration_bucket(avg_duration)

    elif ds_name == "Dataset5":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["billing_pattern"] = most_common(metas, "billing_pattern", "none")
        out["org_signature"] = most_common(metas, "org_signature", "unknown")
        out["rework_flag"] = most_common(metas, "rework_flag", 0)
        out["duration_bucket"] = duration_bucket(avg_duration)

    elif ds_name == "Dataset6":
        out["final_status"] = most_common(metas, "final_status", "other")
        out["permit_pattern"] = most_common(metas, "permit_pattern", "none")
        out["org_signature"] = most_common(metas, "org_signature", "unknown")
        out["rework_flag"] = most_common(metas, "rework_flag", 0)
        out["duration_bucket"] = duration_bucket(avg_duration)

    return out


def fallback_constraints(proto_meta: List[Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray]:
    ml, cl = [], []
    n = len(proto_meta)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = proto_meta[i], proto_meta[j]
            same_status = a.get("final_status", "other") == b.get("final_status", "other")
            same_path = a.get("main_path", "") == b.get("main_path", "")
            status_known = a.get("final_status", "other") != "other" and b.get("final_status", "other") != "other"
            if status_known and same_status and same_path and len(ml) < 5000:
                ml.append((i, j))
            elif status_known and (not same_status) and (not same_path) and len(cl) < 5000:
                cl.append((i, j))
    return np.array(ml, dtype=np.int64), np.array(cl, dtype=np.int64)


def build_constraints(proto_meta: List[Dict[str, object]], ds_name: str) -> Tuple[np.ndarray, np.ndarray]:
    try:
        return base.graph.build_business_constraints(proto_meta, ds_name, max_ml=5000, max_cl=5000)
    except Exception:
        return fallback_constraints(proto_meta)


def csr_on_prototypes(labels: np.ndarray, proto_meta: List[Dict[str, object]], ds_name: str) -> Tuple[float, float, float, int, int]:
    ml, cl = build_constraints(proto_meta, ds_name)
    return base.compute_csr(labels, ml, cl)


def make_result(
    state: FeatureState,
    method: str,
    metric_X: np.ndarray,
    metric_labels: np.ndarray,
    proto_members: List[np.ndarray],
    uploaded_units: int,
    upload_ratio_bytes: float,
    communication_rounds: int,
    local_time: float,
    aggregation_time: float,
    training_time: float,
    clustering_time: float,
    total_time: float,
) -> DistResult:
    sil, db = compute_metrics(metric_X, metric_labels)
    proto_meta = [aggregate_proto_meta(state.metas, m, state.dataset) for m in proto_members]
    csr, ml_rate, cl_rate, n_ml, n_cl = csr_on_prototypes(metric_labels, proto_meta, state.dataset)
    upload_ratio = uploaded_units / state.raw_traces * 100.0 if state.raw_traces else np.nan
    return DistResult(
        dataset=state.dataset,
        method=method,
        silhouette=sil,
        db=db,
        csr=csr,
        ml_rate=ml_rate,
        cl_rate=cl_rate,
        num_ml=n_ml,
        num_cl=n_cl,
        raw_traces=state.raw_traces,
        uploaded_units=int(uploaded_units),
        upload_ratio_trace=float(upload_ratio),
        upload_ratio_bytes=float(upload_ratio_bytes),
        communication_rounds=int(communication_rounds),
        feature_time_sec=state.feature_time_sec,
        local_time_sec=float(local_time),
        aggregation_time_sec=float(aggregation_time),
        training_time_sec=float(training_time),
        clustering_time_sec=float(clustering_time),
        end_to_end_time_sec=float(total_time),
    )

# =============================================================================
# Baselines
# =============================================================================

def run_local_global_kmeans(state: FeatureState) -> DistResult:
    total_start = time.perf_counter() - state.feature_time_sec

    start_local = time.perf_counter()
    proto_X, proto_members, _ = fit_local_prototypes(state.X, state.clients)
    local_time = time.perf_counter() - start_local

    start_agg = time.perf_counter()
    km_global = choose_clusterer(proto_X.shape[0], CLUSTER_NUM)
    proto_labels = km_global.fit_predict(proto_X)
    aggregation_time = time.perf_counter() - start_agg

    uploaded_units = proto_X.shape[0]
    raw_bytes = max(state.raw_traces * state.X.shape[1] * 4, 1)
    upload_bytes = uploaded_units * state.X.shape[1] * 4

    total_time = time.perf_counter() - total_start
    return make_result(
        state, "Local KMeans + Global KMeans", proto_X, proto_labels, proto_members,
        uploaded_units, upload_bytes / raw_bytes * 100.0, 1,
        local_time, aggregation_time, 0.0, 0.0, total_time
    )


def run_prototype_based(state: FeatureState) -> DistResult:
    total_start = time.perf_counter() - state.feature_time_sec

    start_local = time.perf_counter()
    proto_X, proto_members, _ = fit_local_medoids(state.X, state.clients)
    local_time = time.perf_counter() - start_local

    start_cluster = time.perf_counter()
    labels = choose_clusterer(proto_X.shape[0], CLUSTER_NUM).fit_predict(proto_X)
    clustering_time = time.perf_counter() - start_cluster

    uploaded_units = proto_X.shape[0]
    raw_bytes = max(state.raw_traces * state.X.shape[1] * 4, 1)
    upload_bytes = uploaded_units * state.X.shape[1] * 4
    total_time = time.perf_counter() - total_start

    return make_result(
        state, "Prototype-based distributed clustering", proto_X, labels, proto_members,
        uploaded_units, upload_bytes / raw_bytes * 100.0, 1,
        local_time, 0.0, 0.0, clustering_time, total_time
    )


def run_fedkmeans(state: FeatureState) -> DistResult:
    total_start = time.perf_counter() - state.feature_time_sec
    X = state.X
    rng = np.random.default_rng(SEED)

    start_train = time.perf_counter()
    if X.shape[0] <= 50000:
        init_idx = rng.choice(np.arange(X.shape[0]), size=min(5000, X.shape[0]), replace=False)
        centers = KMeans(n_clusters=CLUSTER_NUM, random_state=SEED, n_init="auto").fit(X[init_idx]).cluster_centers_
    else:
        init_idx = rng.choice(np.arange(X.shape[0]), size=50000, replace=False)
        centers = MiniBatchKMeans(n_clusters=CLUSTER_NUM, random_state=SEED, batch_size=4096, n_init="auto").fit(X[init_idx]).cluster_centers_
    centers = centers.astype(np.float32)

    for _ in range(FED_ROUNDS):
        global_sums = np.zeros_like(centers, dtype=np.float64)
        global_counts = np.zeros(CLUSTER_NUM, dtype=np.float64)
        for idx in state.clients:
            Xi = X[idx]
            lab = nearest_center_labels(Xi, centers)
            for k in range(CLUSTER_NUM):
                mask = lab == k
                if np.any(mask):
                    global_sums[k] += Xi[mask].sum(axis=0)
                    global_counts[k] += np.sum(mask)
        for k in range(CLUSTER_NUM):
            if global_counts[k] > 0:
                centers[k] = (global_sums[k] / global_counts[k]).astype(np.float32)
    train_time = time.perf_counter() - start_train

    start_local = time.perf_counter()
    # Final server-side units: local prototypes assigned to final global centers.
    proto_X, proto_members, _ = fit_local_prototypes(X, state.clients)
    proto_labels = nearest_center_labels(proto_X, centers)
    local_time = time.perf_counter() - start_local

    uploaded_units = FED_ROUNDS * len(state.clients) * CLUSTER_NUM
    raw_bytes = max(state.raw_traces * X.shape[1] * 4, 1)
    upload_bytes = uploaded_units * X.shape[1] * 4
    total_time = time.perf_counter() - total_start

    return make_result(
        state, "FedKMeans", proto_X, proto_labels, proto_members,
        uploaded_units, upload_bytes / raw_bytes * 100.0, FED_ROUNDS,
        local_time, 0.0, train_time, 0.0, total_time
    )

# =============================================================================
# Federated neural baselines
# =============================================================================

def clone_model(model: torch.nn.Module) -> torch.nn.Module:
    m = copy.deepcopy(model)
    return m


def sample_client_tensor(X: np.ndarray, idx: np.ndarray) -> torch.Tensor:
    if len(idx) > MAX_LOCAL_TRAIN_SAMPLES:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(idx, size=MAX_LOCAL_TRAIN_SAMPLES, replace=False)
    return torch.from_numpy(X[idx].astype(np.float32))


def iter_batches(tensor: torch.Tensor, batch_size: int = FED_BATCH_SIZE) -> Iterable[torch.Tensor]:
    n = tensor.shape[0]
    perm = torch.randperm(n)
    for st in range(0, n, batch_size):
        yield tensor[perm[st:st + batch_size]]


def average_states(states: List[Dict[str, torch.Tensor]], weights: List[float]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    total = float(sum(weights)) + 1e-12
    for key in states[0].keys():
        val = None
        for st, w in zip(states, weights):
            contrib = st[key].detach().cpu().float() * (w / total)
            val = contrib if val is None else val + contrib
        out[key] = val
    return out


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def encode_all(model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(X.astype(np.float32))
    outs = []
    with torch.no_grad():
        for st in range(0, tensor.shape[0], FED_BATCH_SIZE):
            xb = tensor[st:st + FED_BATCH_SIZE].to(device)
            z, _ = model(xb)
            outs.append(z.cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def federated_train(state: FeatureState, use_dec: bool) -> Tuple[np.ndarray, int, float]:
    """Return embeddings, parameter_count, training_time."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = state.X.shape[1]
    latent_dim = min(32, max(8, input_dim // 2))
    global_model = base.SmallDEC(input_dim=input_dim, latent_dim=latent_dim).to(device)
    param_count = count_parameters(global_model)

    start_train = time.perf_counter()
    client_tensors = [sample_client_tensor(state.X, idx) for idx in state.clients]
    client_weights = [float(t.shape[0]) for t in client_tensors]

    # Stage 1: federated autoencoder pretraining.
    for _ in range(FED_ROUNDS):
        local_states = []
        for tensor in client_tensors:
            local_model = clone_model(global_model).to(device)
            local_model.train()
            opt = torch.optim.Adam(local_model.parameters(), lr=1e-3, weight_decay=1e-5)
            for _ep in range(FED_LOCAL_EPOCHS):
                for xb in iter_batches(tensor, FED_BATCH_SIZE):
                    xb = xb.to(device)
                    _, x_hat = local_model(xb)
                    loss = F.mse_loss(x_hat, xb)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
                    opt.step()
            local_states.append({k: v.cpu() for k, v in local_model.state_dict().items()})
        global_model.load_state_dict(average_states(local_states, client_weights))
        global_model.to(device)

    if use_dec:
        # Initialize cluster centers from the current global embedding.
        Z0 = encode_all(global_model, state.X, device)
        km = choose_clusterer(Z0.shape[0], CLUSTER_NUM).fit(Z0)
        with torch.no_grad():
            global_model.cluster_centers.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device))

        # Stage 2: federated DEC-style refinement.
        for _ in range(max(2, FED_ROUNDS // 2)):
            local_states = []
            for tensor in client_tensors:
                local_model = clone_model(global_model).to(device)
                local_model.train()
                opt = torch.optim.Adam(local_model.parameters(), lr=5e-4, weight_decay=1e-5)
                for _ep in range(FED_LOCAL_EPOCHS):
                    for xb in iter_batches(tensor, FED_BATCH_SIZE):
                        xb = xb.to(device)
                        z, x_hat = local_model(xb)
                        q = base.dec_q(z, local_model.cluster_centers)
                        p = base.dec_target(q).detach()
                        loss = F.kl_div(torch.log(q), p, reduction="batchmean") + 0.05 * F.mse_loss(x_hat, xb)
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
                        opt.step()
                local_states.append({k: v.cpu() for k, v in local_model.state_dict().items()})
            global_model.load_state_dict(average_states(local_states, client_weights))
            global_model.to(device)

    Z = encode_all(global_model, state.X, device)
    train_time = time.perf_counter() - start_train
    return Z, param_count, train_time


def run_fedae_or_feddec(state: FeatureState, method: str, use_dec: bool) -> DistResult:
    total_start = time.perf_counter() - state.feature_time_sec
    Z, param_count, train_time = federated_train(state, use_dec=use_dec)

    start_local = time.perf_counter()
    proto_Z, proto_members, _ = fit_local_prototypes(Z, state.clients)
    local_time = time.perf_counter() - start_local

    start_cluster = time.perf_counter()
    labels = choose_clusterer(proto_Z.shape[0], CLUSTER_NUM).fit_predict(proto_Z)
    clustering_time = time.perf_counter() - start_cluster

    final_proto_upload = proto_Z.shape[0]
    # For neural FL baselines, byte ratio includes model-update uploads plus final embedding prototypes.
    raw_bytes = max(state.raw_traces * state.X.shape[1] * 4, 1)
    model_update_bytes = FED_ROUNDS * len(state.clients) * param_count * 4
    if use_dec:
        model_update_bytes += max(2, FED_ROUNDS // 2) * len(state.clients) * param_count * 4
    proto_bytes = final_proto_upload * proto_Z.shape[1] * 4
    upload_ratio_bytes = (model_update_bytes + proto_bytes) / raw_bytes * 100.0

    # uploaded_units keeps the prototype-like units for readability in the paper table.
    uploaded_units = final_proto_upload
    total_time = time.perf_counter() - total_start
    comm_rounds = FED_ROUNDS + (max(2, FED_ROUNDS // 2) if use_dec else 0)

    return make_result(
        state, method, proto_Z, labels, proto_members,
        uploaded_units, upload_ratio_bytes, comm_rounds,
        local_time, 0.0, train_time, clustering_time, total_time
    )

# =============================================================================
# DMCHI row
# =============================================================================

def run_dmchi_row(ds_name: str, raw_path: str) -> DistResult:
    total_start = time.perf_counter()
    res = base.run_hyper_method(
        ds_name, raw_path, "DMCHI", p=DEFAULT_P, random_centroids=False, train_dmchi=True
    )
    # base.run_hyper_method already measures E2E time; we keep that value.
    upload_ratio_bytes = np.nan
    return DistResult(
        dataset=ds_name,
        method="DMCHI",
        silhouette=res.silhouette,
        db=res.db,
        csr=res.csr,
        ml_rate=res.ml_rate,
        cl_rate=res.cl_rate,
        num_ml=res.num_ml,
        num_cl=res.num_cl,
        raw_traces=res.raw_traces,
        uploaded_units=res.uploaded_traces,
        upload_ratio_trace=res.upload_ratio_trace,
        upload_ratio_bytes=upload_ratio_bytes,
        communication_rounds=1,
        feature_time_sec=res.feature_time_sec,
        local_time_sec=res.summarization_time_sec,
        aggregation_time_sec=res.graph_time_sec,
        training_time_sec=res.training_time_sec,
        clustering_time_sec=res.clustering_time_sec,
        end_to_end_time_sec=res.end_to_end_time_sec if not math.isnan(res.end_to_end_time_sec) else time.perf_counter() - total_start,
    )

# =============================================================================
# Reporting
# =============================================================================

def round_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "silhouette", "db", "csr", "ml_rate", "cl_rate",
        "upload_ratio_trace", "upload_ratio_bytes", "feature_time_sec", "local_time_sec",
        "aggregation_time_sec", "training_time_sec", "clustering_time_sec", "end_to_end_time_sec",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
    return out


def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "silhouette", "db", "csr", "ml_rate", "cl_rate", "uploaded_units",
        "upload_ratio_trace", "upload_ratio_bytes", "communication_rounds",
        "feature_time_sec", "local_time_sec", "aggregation_time_sec",
        "training_time_sec", "clustering_time_sec", "end_to_end_time_sec",
    ]
    summary = df.groupby("method", as_index=False)[cols].mean(numeric_only=True)
    order = {m: i for i, m in enumerate(RUN_METHODS)}
    summary["_order"] = summary["method"].map(order)
    return summary.sort_values("_order").drop(columns="_order")


def save_tables(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    table = summary[["method", "silhouette", "db", "csr", "upload_ratio_trace", "end_to_end_time_sec"]].copy()
    table = round_df(table)
    table = table.rename(columns={
        "method": "Method",
        "silhouette": "Silhouette $\\uparrow$",
        "db": "DB $\\downarrow$",
        "csr": "CSR $\\uparrow$",
        "upload_ratio_trace": "Upload ratio (\\%) $\\downarrow$",
        "end_to_end_time_sec": "End-to-end time (s) $\\downarrow$",
    })
    table.to_latex(
        os.path.join(OUT_DIR, "distributed_federated_table.tex"),
        index=False,
        escape=False,
        caption="Comparison with distributed and federated clustering baselines.",
        label="tab:distributed_federated_baselines",
        float_format="%.4f",
    )

    ds_table = df[["dataset", "method", "silhouette", "db", "csr", "upload_ratio_trace", "end_to_end_time_sec"]].copy()
    ds_table = round_df(ds_table)
    ds_table = ds_table.rename(columns={
        "dataset": "Dataset",
        "method": "Method",
        "silhouette": "Silhouette $\\uparrow$",
        "db": "DB $\\downarrow$",
        "csr": "CSR $\\uparrow$",
        "upload_ratio_trace": "Upload ratio (\\%) $\\downarrow$",
        "end_to_end_time_sec": "End-to-end time (s) $\\downarrow$",
    })
    ds_table.to_latex(
        os.path.join(OUT_DIR, "distributed_federated_dataset_table.tex"),
        index=False,
        escape=False,
        caption="Dataset-level comparison with distributed and federated clustering baselines.",
        label="tab:distributed_federated_dataset",
        float_format="%.4f",
    )


def plot_summary(summary: pd.DataFrame) -> None:
    s = summary.copy()
    x = np.arange(len(s))

    plt.figure(figsize=(12, 5))
    plt.bar(x - 0.25, s["silhouette"], width=0.25, label="Silhouette")
    plt.bar(x, 1.0 / (1.0 + s["db"].astype(float)), width=0.25, label="1/(1+DB)")
    plt.bar(x + 0.25, s["csr"], width=0.25, label="CSR")
    plt.xticks(x, s["method"], rotation=25, ha="right")
    plt.ylabel("Average score")
    plt.title("Distributed/federated baseline comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "distributed_federated_average.png"), dpi=300)
    plt.close()

    cols = ["feature_time_sec", "local_time_sec", "aggregation_time_sec", "training_time_sec", "clustering_time_sec"]
    labels = ["Feature", "Local/prototype", "Aggregation/graph", "Training", "Clustering"]
    b = s[["method"] + cols].fillna(0.0)
    plt.figure(figsize=(12, 5))
    bottom = np.zeros(len(b))
    for col, lab in zip(cols, labels):
        vals = b[col].to_numpy(dtype=float)
        plt.bar(x, vals, bottom=bottom, label=lab)
        bottom += vals
    plt.xticks(x, b["method"], rotation=25, ha="right")
    plt.ylabel("Average time (s)")
    plt.title("End-to-end time breakdown")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "distributed_federated_time_breakdown.png"), dpi=300)
    plt.close()

# =============================================================================
# Main experiment
# =============================================================================

def run_dataset(ds_name: str, raw_path: str) -> List[DistResult]:
    print("\n" + "=" * 90)
    print(f"Running distributed/federated baselines on {ds_name}")
    print("=" * 90)

    rows: List[DistResult] = []

    # Load once for the non-DMCHI distributed baselines.
    try:
        state = load_feature_state(ds_name, raw_path)
    except Exception as e:
        print(f"FAILED to load feature state for {ds_name}: {e}")
        raise

    methods = [
        ("Local KMeans + Global KMeans", lambda: run_local_global_kmeans(state)),
        ("FedKMeans", lambda: run_fedkmeans(state)),
        ("FedAE + KMeans", lambda: run_fedae_or_feddec(state, "FedAE + KMeans", use_dec=False)),
        ("FedDEC", lambda: run_fedae_or_feddec(state, "FedDEC", use_dec=True)),
        ("Prototype-based distributed clustering", lambda: run_prototype_based(state)),
        ("DMCHI", lambda: run_dmchi_row(ds_name, raw_path)),
    ]

    for method, fn in methods:
        print(f"\n--- {ds_name} | {method} ---")
        try:
            set_seed(SEED)
            res = fn()
            rows.append(res)
            print(
                f"Done: Sil={res.silhouette:.4f}, DB={res.db:.4f}, "
                f"CSR={res.csr if not math.isnan(res.csr) else float('nan'):.4f}, "
                f"Upload={res.upload_ratio_trace:.4f}%, E2E={res.end_to_end_time_sec:.2f}s"
            )
        except Exception as e:
            print(f"FAILED: {ds_name} | {method}: {e}")
            rows.append(DistResult(
                dataset=ds_name, method=method, silhouette=np.nan, db=np.nan, csr=np.nan,
                ml_rate=np.nan, cl_rate=np.nan, num_ml=0, num_cl=0, raw_traces=0,
                uploaded_units=0, upload_ratio_trace=np.nan, upload_ratio_bytes=np.nan,
                communication_rounds=0, feature_time_sec=np.nan, local_time_sec=np.nan,
                aggregation_time_sec=np.nan, training_time_sec=np.nan,
                clustering_time_sec=np.nan, end_to_end_time_sec=np.nan,
            ))
    return rows


def main() -> None:
    set_seed(SEED)
    all_rows: List[Dict[str, object]] = []

    for ds in DATASETS:
        ds_name = ds["name"]
        try:
            raw_path = resolve_path(ds["path"])
        except FileNotFoundError as e:
            print(f"Skipping {ds_name}: {e}")
            continue
        rows = run_dataset(ds_name, raw_path)
        all_rows.extend([r.as_dict() for r in rows])
        pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, "distributed_federated_partial.csv"), index=False)

    if not all_rows:
        raise RuntimeError("No distributed/federated baseline results were generated.")

    df = pd.DataFrame(all_rows)
    order = {m: i for i, m in enumerate(RUN_METHODS)}
    df["_order"] = df["method"].map(order)
    df = df.sort_values(["dataset", "_order"]).drop(columns="_order")

    raw_path = os.path.join(OUT_DIR, "distributed_federated_raw_results.csv")
    summary_path = os.path.join(OUT_DIR, "distributed_federated_summary.csv")
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    summary = make_summary(df)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    save_tables(df, summary)
    plot_summary(summary)

    print("\n" + "=" * 90)
    print("Distributed/federated baseline comparison completed.")
    print(f"Raw results:     {raw_path}")
    print(f"Summary results: {summary_path}")
    print(f"LaTeX table:     {OUT_DIR}/distributed_federated_table.tex")
    print(f"Figures:         {FIG_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()
