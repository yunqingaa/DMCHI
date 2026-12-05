from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pm4py.objects.log.importer.xes import importer as xes_importer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import getdata as data
import Hyper_Instance as hyper
import build_graph as graph
import model as dmchi_model

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
CLUSTER_NUM = 5
DEFAULT_P = 5
DEFAULT_KN = 3
MAX_METRIC_SAMPLES = 5000
DEC_EPOCHS = 25
DEC_BATCH_SIZE = 2048

PRODUCT_DIR = Path("product")
RESULT_DIR = Path("result")
OUT_DIR = Path("baseline_csr_all")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRODUCT_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

METHOD_ORDER = [
    "n-gram + KMeans",
    "Feature concatenation + KMeans",
    "DEC",
    "Single-centroid DMCHI",
    "Random-centroid DMCHI",
    "Multi-view Graph + KMeans",
    "DMCHI",
]

# =============================================================================
# Basic utilities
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
    raise FileNotFoundError(f"Cannot find dataset file. Tried: {candidates}")


def raw_trace_count(raw_path: str) -> int:
    log = xes_importer.apply(raw_path)
    return len(log)


def choose_kmeans(n_samples: int, n_clusters: int = CLUSTER_NUM) -> KMeans:
    return KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)


def safe_sample_indices(labels: np.ndarray, max_samples: int = MAX_METRIC_SAMPLES) -> np.ndarray:
    labels = np.asarray(labels)
    n = len(labels)
    if n <= max_samples:
        return np.arange(n)
    rng = np.random.default_rng(SEED)
    unique = np.unique(labels)
    parts = []
    per_cluster = max(2, max_samples // max(len(unique), 1))
    for c in unique:
        idx = np.where(labels == c)[0]
        if len(idx) > 0:
            parts.append(rng.choice(idx, size=min(per_cluster, len(idx)), replace=False))
    idx_all = np.concatenate(parts) if parts else np.arange(n)
    if len(idx_all) < max_samples:
        remain = np.setdiff1d(np.arange(n), idx_all)
        if len(remain) > 0:
            extra = rng.choice(remain, size=min(max_samples - len(idx_all), len(remain)), replace=False)
            idx_all = np.concatenate([idx_all, extra])
    if len(idx_all) > max_samples:
        idx_all = rng.choice(idx_all, size=max_samples, replace=False)
    return np.sort(idx_all)


def compute_internal_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    X = np.asarray(X)
    labels = np.asarray(labels)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "ch": np.nan, "db": np.nan}
    idx = safe_sample_indices(labels)
    X_eval = X[idx]
    y_eval = labels[idx]
    if len(np.unique(y_eval)) < 2:
        return {"silhouette": np.nan, "ch": np.nan, "db": np.nan}
    out = {}
    try:
        out["silhouette"] = float(silhouette_score(X_eval, y_eval))
    except Exception:
        out["silhouette"] = np.nan
    try:
        out["ch"] = float(calinski_harabasz_score(X_eval, y_eval))
    except Exception:
        out["ch"] = np.nan
    try:
        out["db"] = float(davies_bouldin_score(X_eval, y_eval))
    except Exception:
        out["db"] = np.nan
    return out


def load_constraints(ds_name: str) -> Tuple[np.ndarray, np.ndarray]:
    gpath = PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz"
    if not gpath.exists():
        return np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)
    d = np.load(gpath, allow_pickle=True)
    ml = d["must_link_pairs"] if "must_link_pairs" in d.files else np.empty((0, 2), dtype=np.int64)
    cl = d["cannot_link_pairs"] if "cannot_link_pairs" in d.files else np.empty((0, 2), dtype=np.int64)
    return np.asarray(ml, dtype=np.int64), np.asarray(cl, dtype=np.int64)


def compute_constraint_metrics(labels: np.ndarray, ml: np.ndarray, cl: np.ndarray) -> Dict[str, float]:
    labels = np.asarray(labels)
    n = len(labels)

    def valid_pairs(pairs: np.ndarray) -> np.ndarray:
        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.size == 0:
            return np.empty((0, 2), dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            return np.empty((0, 2), dtype=np.int64)
        mask = (
            (pairs[:, 0] >= 0) & (pairs[:, 0] < n) &
            (pairs[:, 1] >= 0) & (pairs[:, 1] < n)
        )
        return pairs[mask]

    ml = valid_pairs(ml)
    cl = valid_pairs(cl)

    ml_sat = int(np.sum(labels[ml[:, 0]] == labels[ml[:, 1]])) if len(ml) > 0 else 0
    cl_sat = int(np.sum(labels[cl[:, 0]] != labels[cl[:, 1]])) if len(cl) > 0 else 0
    total = len(ml) + len(cl)

    return {
        "csr": (ml_sat + cl_sat) / total if total > 0 else np.nan,
        "ml_rate": ml_sat / len(ml) if len(ml) > 0 else np.nan,
        "cl_rate": cl_sat / len(cl) if len(cl) > 0 else np.nan,
        "num_ml": int(len(ml)),
        "num_cl": int(len(cl)),
    }


def count_centroids(ds_name: str) -> Tuple[int, int, float]:
    f = PRODUCT_DIR / f"centroids_result_{ds_name}.json"
    if not f.exists():
        return 0, 0, np.nan
    with open(f, "r", encoding="utf-8") as fp:
        obj = json.load(fp)
    n_hyper = len(obj)
    n_centroids = int(sum(len(v) for v in obj.values()))
    avg_p = n_centroids / n_hyper if n_hyper > 0 else np.nan
    return n_hyper, n_centroids, avg_p


# =============================================================================
# Graph / feature preparation
# =============================================================================


def refresh_graph_vocabs() -> None:
    if hasattr(graph, "build_global_vocabs"):
        graph.GLOBAL_NGRAM_VOCAB, graph.GLOBAL_RES_VOCAB = graph.build_global_vocabs()


def ensure_default_graph(ds_name: str, raw_path: str) -> None:
    """Ensure p=5, k_n=3 graph exists. Existing files are reused."""
    gpath = PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz"
    cpath = PRODUCT_DIR / f"centroids_result_{ds_name}.json"
    xpath = PRODUCT_DIR / f"centroid_traces_{ds_name}.xes"
    if gpath.exists() and cpath.exists() and xpath.exists():
        return
    feature_path = PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"
    if not feature_path.exists():
        print(f"  Build features for {ds_name}")
        data.readfile(ds_name, raw_path)
    print(f"  Build default hyper-instances and graph for {ds_name}")
    hyper.run_centroid_pipeline(dataset_name=ds_name, RAW_XES_PATH=raw_path, K=DEFAULT_P)
    graph.KNN_NEIGHBORS = DEFAULT_KN
    refresh_graph_vocabs()
    graph.build_multi_view_graph(ds_name)


def load_graph_features(ds_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gpath = PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz"
    d = np.load(gpath, allow_pickle=True)
    X_cf = np.asarray(d["cf_feat"], dtype=np.float32)
    X_org = np.asarray(d["org_feat"], dtype=np.float32)
    X_per = np.asarray(d["per_feat"], dtype=np.float32)
    A_cf = np.asarray(d["adj_cf"], dtype=np.float32)
    A_org = np.asarray(d["adj_org"], dtype=np.float32)
    A_per = np.asarray(d["adj_per"], dtype=np.float32)
    return X_cf, X_org, X_per, A_cf, A_org, A_per


def concat_features(ds_name: str) -> np.ndarray:
    X_cf, X_org, X_per, _, _, _ = load_graph_features(ds_name)
    X = np.hstack([X_cf, X_org, X_per])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return StandardScaler().fit_transform(X)


def graph_smoothed_features(ds_name: str) -> np.ndarray:
    X_cf, X_org, X_per, A_cf, A_org, A_per = load_graph_features(ds_name)

    def row_norm(A):
        return A / (A.sum(axis=1, keepdims=True) + 1e-8)

    X = np.hstack([row_norm(A_cf) @ X_cf, row_norm(A_org) @ X_org, row_norm(A_per) @ X_per])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = StandardScaler().fit_transform(X)
    if X.shape[1] > 128 and X.shape[0] > 3:
        n_comp = min(64, X.shape[0] - 1, X.shape[1] - 1)
        X = TruncatedSVD(n_components=n_comp, random_state=SEED).fit_transform(X)
    return X


# =============================================================================
# Small DEC-style baseline
# =============================================================================


class SmallDEC(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 32):
        super().__init__()
        hidden = min(256, max(64, input_dim * 2))
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, input_dim))
        self.cluster_centers = nn.Parameter(torch.empty(CLUSTER_NUM, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def forward(self, x):
        z = self.encoder(x)
        xhat = self.decoder(z)
        return z, xhat


def dec_q(z, centers, nu=1.0):
    dist = torch.sum((z.unsqueeze(1) - centers) ** 2, dim=2)
    q = (1.0 + dist / nu) ** (-(nu + 1.0) / 2.0)
    q = q / (q.sum(dim=1, keepdim=True) + 1e-8)
    return torch.clamp(q, 1e-8, 1.0)


def dec_target(q):
    weight = q ** 2 / (q.sum(dim=0, keepdim=True) + 1e-8)
    p = weight / (weight.sum(dim=1, keepdim=True) + 1e-8)
    return torch.clamp(p, 1e-8, 1.0)


def run_dec_labels(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    model = SmallDEC(input_dim=X.shape[1], latent_dim=min(32, max(2, X.shape[1] // 2))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    tensor = torch.from_numpy(X)
    n = X.shape[0]
    batch = min(DEC_BATCH_SIZE, n)

    # AE pretrain
    model.train()
    for _ in range(max(5, DEC_EPOCHS // 2)):
        perm = torch.randperm(n)
        for st in range(0, n, batch):
            idx = perm[st: st + batch]
            xb = tensor[idx].to(device)
            z, xhat = model(xb)
            loss = F.mse_loss(xhat, xb)
            opt.zero_grad(); loss.backward(); opt.step()

    # initialize centers
    model.eval()
    with torch.no_grad():
        z_all = []
        for st in range(0, n, batch):
            z, _ = model(tensor[st: st + batch].to(device))
            z_all.append(z.cpu().numpy())
        Z = np.vstack(z_all)
    km = choose_kmeans(n).fit(Z)
    with torch.no_grad():
        model.cluster_centers.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device))

    # DEC refine
    model.train()
    for _ in range(max(5, DEC_EPOCHS // 2)):
        perm = torch.randperm(n)
        for st in range(0, n, batch):
            idx = perm[st: st + batch]
            xb = tensor[idx].to(device)
            z, xhat = model(xb)
            q = dec_q(z, model.cluster_centers)
            p = dec_target(q).detach()
            loss = F.kl_div(torch.log(q), p, reduction="batchmean") + 0.05 * F.mse_loss(xhat, xb)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        z_all = []
        for st in range(0, n, batch):
            z, _ = model(tensor[st: st + batch].to(device))
            z_all.append(z.cpu().numpy())
        Z = np.vstack(z_all)
    labels = choose_kmeans(n).fit_predict(Z)
    return Z, labels


# =============================================================================
# Temporary rebuild helpers for DMCHI variants
# =============================================================================


def backup_files(ds_name: str) -> Dict[Path, Optional[Path]]:
    files = [
        PRODUCT_DIR / f"centroids_result_{ds_name}.json",
        PRODUCT_DIR / f"centroid_traces_{ds_name}.xes",
        PRODUCT_DIR / f"multi_view_graph_{ds_name}.npz",
        RESULT_DIR / f"cluster_result_{ds_name}.npz",
    ]
    bdir = OUT_DIR / "_backup" / ds_name
    bdir.mkdir(parents=True, exist_ok=True)
    mapping: Dict[Path, Optional[Path]] = {}
    for f in files:
        if f.exists():
            bf = bdir / f.name
            shutil.copy2(f, bf)
            mapping[f] = bf
        else:
            mapping[f] = None
    return mapping


def restore_files(mapping: Dict[Path, Optional[Path]]) -> None:
    for original, backup in mapping.items():
        if backup is not None and backup.exists():
            shutil.copy2(backup, original)
        elif original.exists():
            original.unlink()


def build_regular_graph(ds_name: str, raw_path: str, p: int) -> None:
    feature_path = PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"
    if not feature_path.exists():
        data.readfile(ds_name, raw_path)
    hyper.run_centroid_pipeline(dataset_name=ds_name, RAW_XES_PATH=raw_path, K=p)
    graph.KNN_NEIGHBORS = DEFAULT_KN
    refresh_graph_vocabs()
    graph.build_multi_view_graph(ds_name)


def build_random_graph(ds_name: str, raw_path: str, p: int) -> None:
    feature_path = PRODUCT_DIR / f"multi_view_features_{ds_name}.npz"
    if not feature_path.exists():
        data.readfile(ds_name, raw_path)
    clusters, _ = hyper.generate_fine_grained_clusters(ds_name, OVER_CLUSTER_NUM=None)
    id2seq, _id2freq = hyper.load_trace_mapping(ds_name)
    rng = random.Random(SEED)
    final_centroids: Dict[str, List[Tuple[str, int]]] = {}
    for cid, traces_list in clusters.items():
        unique_by_seq: Dict[str, Tuple[str, int]] = {}
        for item in traces_list:
            tid = str(list(item.keys())[0])
            freq = int(list(item.values())[0])
            seq = id2seq.get(tid, "")
            if seq not in unique_by_seq:
                unique_by_seq[seq] = (tid, freq)
        candidates = list(unique_by_seq.values())
        rng.shuffle(candidates)
        selected = candidates[: min(p, len(candidates))]
        if selected:
            final_centroids[str(cid)] = selected
    with open(PRODUCT_DIR / f"centroids_result_{ds_name}.json", "w", encoding="utf-8") as f:
        json.dump(final_centroids, f, ensure_ascii=False, indent=2)
    hyper.filter_and_save_log(final_centroids, ds_name, raw_path)
    graph.KNN_NEIGHBORS = DEFAULT_KN
    refresh_graph_vocabs()
    graph.build_multi_view_graph(ds_name)


def train_dmchi_current_graph(ds_name: str) -> Tuple[np.ndarray, np.ndarray]:
    dmchi_model.CLUSTER_NUM = CLUSTER_NUM
    if hasattr(dmchi_model, "GAMMA1"):
        dmchi_model.GAMMA1 = 1.0
    if hasattr(dmchi_model, "GAMMA2"):
        dmchi_model.GAMMA2 = 0.2
    set_seed(SEED)
    embedding, labels = dmchi_model.train_dataset(ds_name)
    return np.asarray(embedding), np.asarray(labels)


# =============================================================================
# Evaluation runners
# =============================================================================


@dataclass
class Row:
    dataset: str
    method: str
    silhouette: float
    ch: float
    db: float
    csr: float
    ml_rate: float
    cl_rate: float
    num_ml: int
    num_cl: int
    upload_ratio_trace: float
    uploaded_traces: int
    hyper_instances: int
    avg_p: float
    end_to_end_time_sec: float

    def as_dict(self):
        return self.__dict__.copy()


def make_row(ds_name: str, method: str, X: np.ndarray, labels: np.ndarray, raw_traces: int, uploaded_traces: int, hyper_instances: int, avg_p: float, elapsed: float) -> Row:
    metrics = compute_internal_metrics(X, labels)
    ml, cl = load_constraints(ds_name)
    con = compute_constraint_metrics(labels, ml, cl)
    return Row(
        dataset=ds_name,
        method=method,
        silhouette=metrics["silhouette"],
        ch=metrics["ch"],
        db=metrics["db"],
        csr=con["csr"],
        ml_rate=con["ml_rate"],
        cl_rate=con["cl_rate"],
        num_ml=int(con["num_ml"]),
        num_cl=int(con["num_cl"]),
        upload_ratio_trace=(uploaded_traces / raw_traces * 100.0) if raw_traces > 0 else np.nan,
        uploaded_traces=int(uploaded_traces),
        hyper_instances=int(hyper_instances),
        avg_p=float(avg_p) if not np.isnan(avg_p) else np.nan,
        end_to_end_time_sec=float(elapsed),
    )


def run_simple_kmeans_method(ds_name: str, method: str, feature_type: str, raw_traces: int) -> Row:
    start = time.perf_counter()
    if feature_type == "cf":
        X_cf, _, _, _, _, _ = load_graph_features(ds_name)
        X = StandardScaler().fit_transform(np.nan_to_num(X_cf))
    elif feature_type == "concat":
        X = concat_features(ds_name)
    elif feature_type == "graph":
        X = graph_smoothed_features(ds_name)
    else:
        raise ValueError(feature_type)
    labels = choose_kmeans(X.shape[0]).fit_predict(X)
    elapsed = time.perf_counter() - start
    n_hyper, n_centroids, avg_p = count_centroids(ds_name)
    uploaded = raw_traces if method in {"n-gram + KMeans", "Feature concatenation + KMeans", "DEC"} else n_centroids
    return make_row(ds_name, method, X, labels, raw_traces, uploaded, n_hyper, avg_p, elapsed)


def run_dec_method(ds_name: str, raw_traces: int) -> Row:
    start = time.perf_counter()
    X = concat_features(ds_name)
    Z, labels = run_dec_labels(X)
    elapsed = time.perf_counter() - start
    n_hyper, n_centroids, avg_p = count_centroids(ds_name)
    return make_row(ds_name, "DEC", Z, labels, raw_traces, raw_traces, n_hyper, avg_p, elapsed)


def run_dmchi_full(ds_name: str, raw_traces: int) -> Row:
    start = time.perf_counter()
    rpath = RESULT_DIR / f"cluster_result_{ds_name}.npz"
    labels = None
    embedding = None
    if rpath.exists():
        d = np.load(rpath, allow_pickle=True)
        if "cluster_pred" in d.files:
            labels = np.asarray(d["cluster_pred"])
        elif "labels" in d.files:
            labels = np.asarray(d["labels"])
        if "embedding" in d.files:
            embedding = np.asarray(d["embedding"])
        elif "Z" in d.files:
            embedding = np.asarray(d["Z"])
    if labels is None or embedding is None:
        embedding, labels = train_dmchi_current_graph(ds_name)
    elapsed = time.perf_counter() - start
    n_hyper, n_centroids, avg_p = count_centroids(ds_name)
    return make_row(ds_name, "DMCHI", embedding, labels, raw_traces, n_centroids, n_hyper, avg_p, elapsed)


def run_dmchi_variant(ds_name: str, raw_path: str, raw_traces: int, method: str) -> Row:
    backup = backup_files(ds_name)
    try:
        start = time.perf_counter()
        if method == "Single-centroid DMCHI":
            build_regular_graph(ds_name, raw_path, p=1)
        elif method == "Random-centroid DMCHI":
            build_random_graph(ds_name, raw_path, p=DEFAULT_P)
        else:
            raise ValueError(method)
        embedding, labels = train_dmchi_current_graph(ds_name)
        elapsed = time.perf_counter() - start
        n_hyper, n_centroids, avg_p = count_centroids(ds_name)
        row = make_row(ds_name, method, embedding, labels, raw_traces, n_centroids, n_hyper, avg_p, elapsed)
        return row
    finally:
        restore_files(backup)


# =============================================================================
# Main
# =============================================================================


def run_one_dataset(ds: Dict[str, str]) -> List[Row]:
    ds_name = ds["name"]
    raw_path = resolve_path(ds["path"])
    print("\n" + "=" * 90)
    print(f"Dataset: {ds_name}")
    print("=" * 90)

    raw_traces = raw_trace_count(raw_path)
    print(f"Raw traces: {raw_traces}")
    ensure_default_graph(ds_name, raw_path)

    rows: List[Row] = []

    jobs = [
        ("n-gram + KMeans", lambda: run_simple_kmeans_method(ds_name, "n-gram + KMeans", "cf", raw_traces)),
        ("Feature concatenation + KMeans", lambda: run_simple_kmeans_method(ds_name, "Feature concatenation + KMeans", "concat", raw_traces)),
        ("DEC", lambda: run_dec_method(ds_name, raw_traces)),
        ("Single-centroid DMCHI", lambda: run_dmchi_variant(ds_name, raw_path, raw_traces, "Single-centroid DMCHI")),
        ("Random-centroid DMCHI", lambda: run_dmchi_variant(ds_name, raw_path, raw_traces, "Random-centroid DMCHI")),
        ("Multi-view Graph + KMeans", lambda: run_simple_kmeans_method(ds_name, "Multi-view Graph + KMeans", "graph", raw_traces)),
        ("DMCHI", lambda: run_dmchi_full(ds_name, raw_traces)),
    ]

    for method, fn in jobs:
        print(f"  Running {method} ...")
        try:
            set_seed(SEED)
            row = fn()
            rows.append(row)
            print(
                f"    Sil={row.silhouette:.4f}, DB={row.db:.4f}, CSR={row.csr:.4f}, "
                f"ML={row.ml_rate:.4f}, CL={row.cl_rate:.4f}, Upload={row.upload_ratio_trace:.4f}%"
            )
        except Exception as e:
            print(f"    FAILED: {e}")
            rows.append(Row(ds_name, method, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, np.nan, 0, 0, np.nan, np.nan))

    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "silhouette", "ch", "db", "csr", "ml_rate", "cl_rate",
        "upload_ratio_trace", "uploaded_traces", "hyper_instances", "avg_p", "end_to_end_time_sec"
    ]
    out = df.groupby("method", as_index=False)[numeric_cols].mean(numeric_only=True)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out["_order"] = out["method"].map(order)
    out = out.sort_values("_order").drop(columns="_order")
    return out


def save_latex(summary: pd.DataFrame) -> None:
    table = summary[["method", "silhouette", "db", "csr", "ml_rate", "cl_rate", "upload_ratio_trace", "end_to_end_time_sec"]].copy()
    table.columns = [
        "Method", "Silhouette $\\uparrow$", "DB $\\downarrow$", "CSR $\\uparrow$",
        "ML-rate $\\uparrow$", "CL-rate $\\uparrow$", "Upload ratio (\\%) $\\downarrow$",
        "End-to-end time (s) $\\downarrow$"
    ]
    tex = table.to_latex(
        index=False,
        escape=False,
        float_format="%.4f",
        caption="Average baseline comparison with CSR computed for all methods on constraint-aligned hyper-instance nodes.",
        label="tab:baseline_all_methods_csr",
    )
    with open(OUT_DIR / "baseline_all_methods_csr_table.tex", "w", encoding="utf-8") as f:
        f.write(tex)


def main() -> None:
    all_rows: List[Dict[str, object]] = []
    for ds in DATASETS:
        rows = run_one_dataset(ds)
        all_rows.extend([r.as_dict() for r in rows])
        pd.DataFrame(all_rows).to_csv(OUT_DIR / "baseline_all_methods_csr_raw_partial.csv", index=False, encoding="utf-8-sig")

    df = pd.DataFrame(all_rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    df["_order"] = df["method"].map(order)
    df = df.sort_values(["dataset", "_order"]).drop(columns="_order")
    df.to_csv(OUT_DIR / "baseline_all_methods_csr_raw.csv", index=False, encoding="utf-8-sig")

    summary = summarize(df)
    summary.to_csv(OUT_DIR / "baseline_all_methods_csr_summary.csv", index=False, encoding="utf-8-sig")
    save_latex(summary)

    print("\n" + "=" * 90)
    print("Done.")
    print(f"Raw results:     {OUT_DIR / 'baseline_all_methods_csr_raw.csv'}")
    print(f"Summary results: {OUT_DIR / 'baseline_all_methods_csr_summary.csv'}")
    print(f"LaTeX table:     {OUT_DIR / 'baseline_all_methods_csr_table.tex'}")
    print("=" * 90)


if __name__ == "__main__":
    main()
