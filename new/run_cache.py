"""Run-local, content-addressed reuse of clustering and original-trace evaluation."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import shutil
import time
import uuid
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))

import numpy as np
import pm4py
import sklearn
import run_management as management
import trace_evaluation as evaluation


def digest(payload, arrays=()):
    value = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
    for name, matrix in arrays:
        matrix = np.ascontiguousarray(matrix)
        if matrix.dtype.hasobject:
            raise ValueError("Object arrays cannot identify cached inputs")
        value.update(json.dumps([name, matrix.shape, matrix.dtype.str]).encode())
        value.update(matrix.tobytes())
    return value.hexdigest()


def root(enabled=True):
    run = management.current_run()
    return run.work / "_dedup" if enabled and run is not None else None


def implementation_hash(paths):
    return {str(Path(path).name): evaluation._hash(Path(path)) for path in paths if path and Path(path).is_file()}


def record(cache, **counts):
    if cache is None:
        return
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "summary.json"
    values = {"clustering_requests":0, "clustering_computations":0, "clustering_reuses":0,
              "evaluation_requests":0, "evaluation_computations":0, "evaluation_reuses":0}
    if path.is_file():
        values.update(json.loads(path.read_text(encoding="utf-8")))
    for key, value in counts.items():
        values[key] = values.get(key, 0) + value
    management._json(path, values)
    management._json(cache.parent.parent / "deduplication_summary.json", values)


def write_report(cache):
    if cache is None or not (cache / "summary.json").is_file():
        return
    values = json.loads((cache / "summary.json").read_text(encoding="utf-8"))
    run_root = cache.parent.parent
    with (run_root / "deduplication_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values))
        writer.writeheader(); writer.writerow(values)
    np.savez_compressed(run_root / "deduplication_summary.npz", **values)


def read_entry(cache, kind, key):
    entry = cache / kind / key
    path = entry / "manifest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["key"] != key:
            return None
        for relative, expected in data["files"].items():
            file = entry / relative
            if not file.resolve().is_relative_to(entry.resolve()) or not file.is_file() or evaluation._hash(file) != expected:
                return None
        return entry, data
    except (OSError, ValueError, KeyError):
        return None


def publish(cache, kind, key, writer, metadata):
    parent = cache / kind
    parent.mkdir(parents=True, exist_ok=True)
    entry = parent / key
    # Never overwrite an existing entry. Corrupted/incomplete entries cause fresh
    # computation; leave their evidence intact instead of trusting or deleting it.
    if entry.exists():
        return
    temporary = parent / f"pending_{uuid.uuid4().hex}"
    temporary.mkdir()
    writer(temporary)
    files = {str(path.relative_to(temporary)): evaluation._hash(path)
             for path in temporary.rglob("*") if path.is_file()}
    management._json(temporary / "manifest.json", {"key": key, "files": files, **metadata})
    temporary.rename(entry)


def clustering(cache, key, compute, source_dir, force_measure=False):
    started = time.perf_counter()
    hit = read_entry(cache, "clustering", key) if cache is not None and not force_measure else None
    record(cache, clustering_requests=1)
    if hit is not None:
        entry, manifest = hit
        with np.load(entry / "outcome.npz", allow_pickle=False) as stored:
            outcome = {name: stored[name].copy() for name in stored.files}
        outcome.update(json.loads((entry / "outcome.json").read_text(encoding="utf-8")))
        record(cache, clustering_reuses=1)
        return outcome, {"clustering_reused": True, "clustering_cache_key": key,
            "clustering_reused_from": manifest["source_dir"], "clustering_seconds": None,
            "source_clustering_seconds": manifest["duration_seconds"],
            "clustering_cache_seconds": time.perf_counter()-started, "clustering_timing_measured": False}
    compute_started = time.perf_counter()
    record(cache, clustering_computations=1)
    outcome = compute()
    duration = time.perf_counter()-compute_started
    if cache is not None:
        def write(folder):
            np.savez_compressed(folder / "outcome.npz", **{name: value for name, value in outcome.items() if isinstance(value, np.ndarray)})
            management._json(folder / "outcome.json", {name: value for name, value in outcome.items() if not isinstance(value, np.ndarray)})
        publish(cache, "clustering", key, write, {"source_dir": str(Path(source_dir).resolve()), "duration_seconds": duration})
    return outcome, {"clustering_reused": False, "clustering_cache_key": key, "clustering_reused_from": None,
        "clustering_seconds": duration, "source_clustering_seconds": duration,
        "clustering_cache_seconds": 0., "clustering_timing_measured": True}


def evaluation_key(dataset_id, labels, raw_path, feature_path, backend, adapter_path):
    payload = {"schema": "original-trace-evaluation-v1", "dataset_id": dataset_id,
        "raw_sha256": evaluation._hash(Path(raw_path)), "feature_sha256": evaluation._hash(Path(feature_path)),
        "protocol": asdict(evaluation.PROTOCOL), "backend": backend,
        "implementation": implementation_hash([backend.get("source_path"), adapter_path]),
        "versions": {"numpy": np.__version__, "pm4py": pm4py.__version__, "sklearn": sklearn.__version__},
        "original_id_labels": sorted((str(tid), int(label)) for tid, label in labels.items())}
    # Running seed is metadata here; metric sampling is fixed by PROTOCOL.sample_seed.
    return digest(payload)


def evaluate(cache, key, compute, output_dir, metadata):
    import evaluation_compat
    started = time.perf_counter()
    output_dir = Path(output_dir)
    record(cache, evaluation_requests=1)
    hit = read_entry(cache, "evaluation", key) if cache is not None else None
    if hit is not None:
        entry, manifest = hit
        shutil.copytree(entry / "artifacts", output_dir)
        result = json.loads((entry / "result.json").read_text(encoding="utf-8"))
        result.update(metadata, evaluation_dir=str(output_dir))
        evaluation_compat.update_artifacts(output_dir, {**metadata, "evaluation_dir": str(output_dir)},
            extra={"evaluation_reused": True, "evaluation_source_seed": manifest["seed"]})
        reference = {"key": key, "source_dir": manifest["source_dir"], "source_seed": manifest["seed"],
                     "target_seed": metadata["seed"], "identity": "exact original ID-label mapping, raw/features hashes, protocol and backend"}
        management._json(output_dir / "evaluation_cache_reference.json", reference)
        record(cache, evaluation_reuses=1)
        return result, {"evaluation_reused": True, "evaluation_cache_key": key,
            "evaluation_reused_from": manifest["source_dir"], "evaluation_seconds": None,
            "source_evaluation_seconds": manifest["duration_seconds"], "evaluation_timing_measured": False,
            "evaluation_cache_seconds": time.perf_counter()-started}
    record(cache, evaluation_computations=1)
    compute_started = time.perf_counter()
    result = compute()
    duration = time.perf_counter()-compute_started
    complete = result.get("evaluation_status") == "complete" and all(
        result.get(name) is not None and np.isfinite(float(result[name])) for name in evaluation.CORE_METRICS)
    if cache is not None and complete:
        def write(folder):
            shutil.copytree(output_dir, folder / "artifacts")
            management._json(folder / "result.json", result)
        publish(cache, "evaluation", key, write, {"source_dir": str(output_dir.resolve()), "seed": metadata["seed"], "duration_seconds": duration})
    return result, {"evaluation_reused": False, "evaluation_cache_key": key, "evaluation_reused_from": None,
        "evaluation_seconds": duration, "source_evaluation_seconds": duration,
        "evaluation_timing_measured": True, "evaluation_cache_seconds": 0.}
