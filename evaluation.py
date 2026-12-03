"""Evaluate original-case labels; never infer identities from XES order."""
import csv
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np


def restore_case_labels(hyperinstance_labels, clusters_variants):
    if set(hyperinstance_labels) != set(clusters_variants):
        raise ValueError("Supply one explicit label for every retained hyperinstance")
    labels = {}
    for hyper_id, cluster_label in hyperinstance_labels.items():
        for case_id in clusters_variants[hyper_id]["case_ids"]:
            case_id = str(case_id)
            if case_id in labels:
                raise ValueError("Duplicate case membership: " + case_id)
            labels[case_id] = int(cluster_label)
    return labels


def evaluate_clustering(dataset_name, raw_xes_path, *, case_labels=None,
                        hyperinstance_labels=None, product_dir="product",
                        result_dir="result", stage_timings=None,
                        pipeline_started_at=None):
    """Internal metrics use original per-case reduced features, not centroid embeddings.

    pipeline_started_at is a perf_counter timestamp captured at pipeline entry.
    Missing upstream timings are recorded as unknown rather than fabricated.
    Unassigned original cases appear in exports with a null/blank label.
    """
    import pm4py
    from pm4py.objects.log.obj import EventLog
    from pm4py.algo.evaluation.simplicity import algorithm as simplicity
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    started = perf_counter()
    timings = dict(stage_timings or {})
    if any(not math.isfinite(float(v)) or v < 0 for v in timings.values()):
        raise ValueError("Stage times must be finite nonnegative seconds")
    if (case_labels is None) == (hyperinstance_labels is None):
        raise ValueError("Supply either case_labels or explicit hyperinstance_labels")
    if hyperinstance_labels is not None:
        with (Path(product_dir) / f"clusters_variants_{dataset_name}.json").open(encoding="utf-8") as f:
            case_labels = restore_case_labels(hyperinstance_labels, json.load(f))
    case_labels = {str(k): int(v) for k, v in case_labels.items()}
    tick = perf_counter()
    log = pm4py.read_xes(str(raw_xes_path), return_legacy_log_object=True)
    traces = {}
    for index, trace in enumerate(log):
        case_id = str(trace.attributes.get("concept:name", f"unknown_{index}"))
        if case_id in traces:
            raise ValueError("Duplicate original case ID: " + case_id)
        traces[case_id] = trace
    if set(case_labels) - set(traces):
        raise ValueError("Assigned IDs missing from original XES")
    timings["evaluation_load_log"] = perf_counter() - tick
    tick = perf_counter()
    with np.load(Path(product_dir) / f"multi_view_features_{dataset_name}.npz", allow_pickle=True) as features:
        ids = [str(x) for x in features["real_ids"]]
        X = features["reduced"]
    if len(ids) != len(X) or len(ids) != len(set(ids)):
        raise ValueError("Feature IDs must be unique and row-aligned")
    if set(case_labels) - set(ids):
        raise ValueError("Assigned cases lack original trajectory features")
    indices = [i for i, cid in enumerate(ids) if cid in case_labels]
    X = X[indices]
    y = np.array([case_labels[ids[i]] for i in indices])
    metrics = {"feature_space": "original_case_reduced", "silhouette": None,
               "calinski_harabasz": None, "davies_bouldin": None}
    if 1 < len(set(y)) < len(y):
        metrics.update(silhouette=float(silhouette_score(X, y)),
                       calinski_harabasz=float(calinski_harabasz_score(X, y)),
                       davies_bouldin=float(davies_bouldin_score(X, y)))
    else:
        metrics["internal_metrics_unavailable_reason"] = "Requires 2 through n-1 clusters"
    timings["evaluation_internal_metrics"] = perf_counter() - tick
    output_dir = Path(result_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / f"process_models_{dataset_name}"
    model_dir.mkdir(exist_ok=True)
    process_metrics = {}
    tick = perf_counter()
    for number, label in enumerate(sorted(set(case_labels.values())), 1):
        cluster_log = EventLog([trace for cid, trace in traces.items() if case_labels.get(cid) == label])
        cluster_started = perf_counter()
        try:
            model = pm4py.discover_petri_net_heuristics(cluster_log)
            pm4py.write_pnml(*model, str(model_dir / f"cluster_{number}.pnml"))
            process_metrics[str(label)] = {
                "case_count": len(cluster_log), "model_file": f"cluster_{number}.pnml",
                "fitness": float(pm4py.fitness_alignments(cluster_log, *model)["average_trace_fitness"]),
                "precision": float(pm4py.precision_alignments(cluster_log, *model)),
                "simplicity": float(simplicity.apply(model[0])),
                "fitness_method": "alignment", "precision_method": "alignment"}
        except Exception as exc:
            process_metrics[str(label)] = {"case_count": len(cluster_log), "error": str(exc)}
        process_metrics[str(label)]["seconds"] = perf_counter() - cluster_started
    timings["evaluation_process_models"] = perf_counter() - tick
    rows = [{"case_id": cid, "cluster_label": case_labels.get(cid)} for cid in traces]
    with (output_dir / f"cluster_labels_{dataset_name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "cluster_label"])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / f"cluster_labels_{dataset_name}.json").write_text(
        json.dumps({r["case_id"]: r["cluster_label"] for r in rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    timings["evaluation_total"] = perf_counter() - started
    metrics.update(process_models=process_metrics, stage_seconds=timings,
                   total_runtime_seconds=(perf_counter() - pipeline_started_at if pipeline_started_at is not None else None),
                   original_case_count=len(traces), assigned_case_count=len(case_labels),
                   unassigned_case_ids=[cid for cid in traces if cid not in case_labels])
    (output_dir / f"cluster_metrics_{dataset_name}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


def evaluate_dataset(dataset_name, cluster_result, raw_xes_path, **kwargs):
    """Evaluate the original-case mapping returned by run_mcentrac."""
    return evaluate_clustering(dataset_name, raw_xes_path,
                               case_labels=cluster_result, **kwargs)
