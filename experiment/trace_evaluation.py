"""One original-trace evaluation protocol for every clustering method."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from run_management import managed_experiment, record_step
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

sys.modules.setdefault("_ci_trace_evaluation", sys.modules[__name__])

CORE_METRICS = ("silhouette", "precision", "simplicity", "fitness")


@dataclass(frozen=True)
class EvaluationProtocol:
    discovery: str = "Inductive Miner"
    noise_threshold: float = 0.0
    disable_fallthroughs: bool = False
    multiprocessing: bool = False
    fitness: str = "token_based_replay.log_fitness"
    precision: str = "ETConformance token precision"
    simplicity: str = "arc_degree"
    simplicity_k: float = 2.0
    aggregate: str = "original_trace_count_weighted; no failed cluster exclusion"
    discovery_evaluation: str = "in_sample"
    silhouette_space: str = "StandardScaler(original trace reduced features), Euclidean"
    silhouette_max_samples: int = 5000
    sample_seed: int = 42
    process_trace_cap: int | None = None
    minimum_cluster_traces: int = 1


PROTOCOL = EvaluationProtocol()


def trace_id_of(trace, position=None):
    value = trace.attributes.get("concept:name", trace.attributes.get("case:concept:name"))
    if value is None or not str(value).strip():
        if position is None:
            raise ValueError("Trace has no ID and no original position was supplied")
        return f"unknown_{position}"
    return str(value).strip()


def core_text(metrics):
    def number(name):
        value = metrics.get(name)
        return "NA" if value is None or not np.isfinite(float(value)) else f"{float(value):.4f}"
    return " | ".join(f"{name}={number(name)}" for name in CORE_METRICS)


@lru_cache(maxsize=32)
def _hash_stat(path, size, mtime):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = Path(path).stat()
    if (after.st_size, after.st_mtime_ns) != (size, mtime):
        raise RuntimeError("Data file changed during evaluation")
    return digest


def _hash(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _hash_stat(str(path), stat.st_size, stat.st_mtime_ns)


def _json(path, value):
    def safe(item):
        if isinstance(item, np.generic):
            return safe(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, dict):
            return {str(k): safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        return item
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_trace_features(dataset_name, feature_path=None):
    path = Path(feature_path or f"product/multi_view_features_{dataset_name}.npz")
    with np.load(path, allow_pickle=True) as stored:
        ids = [str(tid) for tid in stored["real_ids"].tolist()]
        X = np.asarray(stored["reduced"], dtype=np.float64)
        raw_path = str(stored["raw_log_path"].item()) if "raw_log_path" in stored.files else ""
    if len(set(ids)) != len(ids) or X.ndim != 2 or X.shape[0] != len(ids) or not np.isfinite(X).all():
        raise ValueError("Original trace features require unique IDs and finite aligned rows")
    return ids, StandardScaler().fit_transform(X), raw_path, path


def map_hyper_labels(labels, graph_path, expected_ids=None):
    """Use persisted node membership; never infer node order from a separate JSON."""
    labels = np.asarray(labels)
    with np.load(graph_path, allow_pickle=True) as graph:
        required = {"node_cluster_ids", "trace_ids", "trace_node_index"}
        if not required.issubset(graph.files):
            raise ValueError("Graph lacks explicit trace membership; regenerate the graph")
        nodes = graph["node_cluster_ids"].astype(str).tolist()
        ids = graph["trace_ids"].astype(str).tolist()
        indices = graph["trace_node_index"].astype(np.int64)
    if labels.ndim != 1 or len(labels) != len(nodes) or len(set(nodes)) != len(nodes):
        raise ValueError("Hyper labels do not match the recorded graph nodes")
    if len(ids) != len(indices) or len(set(ids)) != len(ids) or np.any(indices < 0) or np.any(indices >= len(labels)):
        raise ValueError("Invalid or overlapping original trace membership")
    if expected_ids is not None and set(ids) != set(map(str, expected_ids)):
        raise ValueError("DMCHI must cover the complete original trace evaluation universe")
    return {tid: int(labels[index]) for tid, index in zip(ids, indices)}


def map_partition_labels(labels, members, trace_ids):
    """Lift distributed prototypes using their actual member indices, with full coverage."""
    if len(labels) != len(members):
        raise ValueError("Prototype labels and member groups differ")
    mapped = {}
    for label, group in zip(labels, members):
        for index in group:
            if not isinstance(index, (int, np.integer)) or not 0 <= index < len(trace_ids):
                raise ValueError("Prototype membership must contain valid original row indices")
            tid = str(trace_ids[int(index)])
            if tid in mapped:
                raise ValueError("Prototype member groups overlap")
            mapped[tid] = int(label)
    if set(mapped) != set(map(str, trace_ids)):
        raise ValueError("Prototype member groups omit original traces")
    return mapped


def _raw_path(dataset_name, saved_path, explicit=None):
    if explicit is not None:
        if not Path(explicit).is_file():
            raise FileNotFoundError(explicit)
        return Path(explicit).resolve()
    if saved_path and Path(saved_path).is_file():
        return Path(saved_path).resolve()
    names = {"Dataset1": "BPI_Challenge_2012.xes", "Dataset2": "BPI_Challenge_2013.xes",
             "Dataset3": "BPI_Challenge_2017.xes", "Dataset4": "BPI_Challenge_2019.xes",
             "Dataset5": "Hospital Billing.xes", "Dataset6": "PermitLog.xes"}
    for parent in Path(__file__).resolve().parents:
        path = parent / "data" / names.get(dataset_name, "missing.xes")
        if path.is_file():
            return path
    raise FileNotFoundError("Original XES unavailable; supply raw_path or regenerate features")


@lru_cache(maxsize=1)
def _load_log(path, size, mtime):
    from pm4py.objects.log.importer.xes import importer
    from pm4py.objects.log.obj import Trace
    raw = importer.apply(path, parameters={"show_progress_bar": False})
    index = {}
    for position, trace in enumerate(raw):
        tid = trace_id_of(trace, position)
        if tid in index:
            raise ValueError(f"Duplicate original trace ID: {tid}")
        ordered = sorted(trace, key=lambda event: (event.get("time:timestamp") is None,
                         event["time:timestamp"].timestamp() if event.get("time:timestamp") is not None else 0.0))
        index[tid] = Trace(ordered, attributes=dict(trace.attributes))
    return index


def discover_and_score(log, protocol=PROTOCOL):
    """A single explicit implementation; errors never select another miner or metric."""
    import pm4py
    from pm4py.algo.evaluation.simplicity import algorithm as simplicity
    from pm4py.algo.evaluation.replay_fitness import algorithm as replay_fitness
    from pm4py.algo.evaluation.precision import algorithm as precision_evaluator
    net, initial, final = pm4py.discover_petri_net_inductive(
        log, noise_threshold=protocol.noise_threshold,
        disable_fallthroughs=protocol.disable_fallthroughs, multi_processing=protocol.multiprocessing,
        activity_key="concept:name", timestamp_key="time:timestamp", case_id_key="case:concept:name")
    parameters = {"show_progress_bar": False, "activity_key": "concept:name",
                  "timestamp_key": "time:timestamp", "case_id_key": "case:concept:name"}
    fitness = replay_fitness.apply(log, net, initial, final, parameters=parameters,
                                   variant=replay_fitness.Variants.TOKEN_BASED)
    precision = precision_evaluator.apply(log, net, initial, final, parameters=parameters,
                                          variant=precision_evaluator.Variants.ETCONFORMANCE_TOKEN)
    simplicity_value = simplicity.apply(net, parameters={"k": protocol.simplicity_k},
                                        variant=simplicity.Variants.SIMPLICITY_ARC_DEGREE)
    values = {"fitness": float(fitness["log_fitness"]), "precision": float(precision),
              "simplicity": float(simplicity_value)}
    if any(not np.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite Petri net quality metric")
    values.update(places=len(net.places), transitions=len(net.transitions), arcs=len(net.arcs))
    return values, (net, initial, final)


def evaluate_original_traces(dataset_name, trace_labels, *, method, seed=42, output_dir,
                             raw_path=None, feature_path=None, protocol=PROTOCOL, dataset_label=None):
    from pm4py.objects.log.obj import EventLog
    import pm4py
    ids, X, saved_raw, feature_file = load_trace_features(dataset_name, feature_path)
    if not isinstance(trace_labels, dict):
        raise TypeError("Supply an explicit original trace ID -> cluster label mapping")
    labels_by_id = {str(tid): int(label) for tid, label in trace_labels.items()}
    if set(labels_by_id) != set(ids):
        raise ValueError(f"Unfair evaluation universe: missing={len(set(ids)-set(labels_by_id))}, extra={len(set(labels_by_id)-set(ids))}")
    labels = np.array([labels_by_id[tid] for tid in ids], dtype=np.int64)
    selected = np.arange(len(ids))
    if len(ids) > protocol.silhouette_max_samples:
        # ID-sorted uniform sampling is independent of method and cluster assignments.
        ordered = np.argsort(np.asarray(ids), kind="stable")
        selected = np.sort(np.random.default_rng(protocol.sample_seed).choice(ordered,
                           protocol.silhouette_max_samples, replace=False))
    valid = 1 < len(np.unique(labels[selected])) < len(selected)
    metrics = {"silhouette": float(silhouette_score(X[selected], labels[selected])) if valid else None,
               "ch": float(calinski_harabasz_score(X[selected], labels[selected])) if valid else None,
               "db": float(davies_bouldin_score(X[selected], labels[selected])) if valid else None}
    source = _raw_path(dataset_name, saved_raw, raw_path)
    stat = source.stat()
    trace_index = _load_log(str(source), stat.st_size, stat.st_mtime_ns)
    if set(ids) - set(trace_index):
        raise ValueError("Feature IDs cannot be aligned to original XES")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    config = {"dataset": dataset_label or dataset_name, "dataset_id": dataset_name, "method": method, "seed": int(seed),
              "evaluation_level": "original_trace", "protocol": asdict(protocol),
              "pm4py_version": pm4py.__version__, "raw_path": str(source), "raw_sha256": _hash(source),
              "feature_sha256": _hash(feature_file), "valid_original_traces": len(ids),
              "num_clusters": len(np.unique(labels)),
              "evaluation_trace_ids": ids, "silhouette_trace_ids": [ids[i] for i in selected]}
    _json(folder / "config.json", config)
    pd.DataFrame({"trace_id": ids, "cluster_label": labels}).to_csv(folder / "trace_labels.csv", index=False)
    np.savez_compressed(folder / "trace_labels.npz", trace_ids=np.asarray(ids), cluster_pred=labels,
                        silhouette_indices=selected)
    process_ids = list(ids)
    if protocol.process_trace_cap is not None and len(ids) > protocol.process_trace_cap:
        process_ids = sorted(np.random.default_rng(protocol.sample_seed).choice(sorted(ids),
                             protocol.process_trace_cap, replace=False).tolist())
    rows = []
    for label in sorted({labels_by_id[tid] for tid in process_ids}):
        members = [tid for tid in process_ids if labels_by_id[tid] == label]
        try:
            values, model = discover_and_score(EventLog([trace_index[tid] for tid in members]), protocol)
            pm4py.write_pnml(*model, str(folder / f"cluster_{label}.pnml"))
            row = {"cluster": label, "n_traces": len(members), "status": "complete", **values}
        except Exception as error:
            row = {"cluster": label, "n_traces": len(members), "status": "failed",
                   "error": f"{type(error).__name__}: {error}"}
        rows.append(row)
    for name in ("precision", "simplicity", "fitness"):
        metrics[name] = (sum(row[name] * row["n_traces"] for row in rows) / len(process_ids)
                         if rows and all(row["status"] == "complete" for row in rows) else None)
    metrics.update(dataset=dataset_label or dataset_name, dataset_id=dataset_name, method=method, seed=int(seed), evaluation_level="original_trace",
                   n_traces=len(ids), num_clusters=len(np.unique(labels)), process_evaluation_traces=len(process_ids),
                   failed_process_clusters=sum(row["status"] != "complete" for row in rows),
                   evaluation_status="partial" if any(row["status"] != "complete" for row in rows) else "complete",
                   evaluation_dir=str(folder))
    _json(folder / "cluster_metrics.json", rows)
    _json(folder / "metrics.json", metrics)
    pd.DataFrame(rows).to_csv(folder / "cluster_metrics.csv", index=False)
    pd.DataFrame([metrics]).to_csv(folder / "metrics.csv", index=False)
    np.savez_compressed(folder / "metrics.npz", **{key: np.nan if value is None else value for key, value in metrics.items()})
    return metrics


@managed_experiment
@record_step
def evaluate_label_file(dataset_name, labels_path, *, method, seed=42, feature_path=None, raw_path=None):
    """Adapter for MTC, K-medoids or external methods with native raw-trace labels.

    CSV: trace_id,cluster_label. NPZ: trace_ids,cluster_pred (or the explicit
    original_trace_ids,original_cluster_pred fields from DMCHI). JSON: ID->label.
    """
    source = Path(labels_path)
    if source.suffix.lower() == ".csv":
        table = pd.read_csv(source, dtype={"trace_id": str})
        ids, labels = table["trace_id"].tolist(), table["cluster_label"].tolist()
    elif source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as stored:
            if "original_trace_ids" in stored.files:
                ids, labels = stored["original_trace_ids"].tolist(), stored["original_cluster_pred"].tolist()
            else:
                ids, labels = stored["trace_ids"].tolist(), stored["cluster_pred"].tolist()
    elif source.suffix.lower() == ".json":
        values = json.loads(source.read_text(encoding="utf-8"))
        ids, labels = list(values), list(values.values())
    else:
        raise ValueError("Labels must be a CSV, JSON or NPZ file with explicit original trace IDs")
    if len(ids) != len(labels) or len(set(map(str, ids))) != len(ids):
        raise ValueError("External labels require unique, aligned original trace IDs")
    import uuid
    folder = Path("external_evaluation") / f"{dataset_name}_{uuid.uuid4().hex}"
    result = evaluate_original_traces(dataset_name, dict(zip(map(str, ids), map(int, labels))),
        method=method, seed=seed, feature_path=feature_path, raw_path=raw_path, output_dir=folder)
    config_file = folder / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config.update(labels_path=str(source.resolve()), labels_sha256=_hash(source))
    _json(config_file, config)
    print(f"{dataset_name} | {method} | {core_text(result)}", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fair original-trace evaluation of external clustering labels")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--raw-log", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate_label_file(args.dataset, args.labels, method=args.method, seed=args.seed,
                        feature_path=args.features, raw_path=args.raw_log)
