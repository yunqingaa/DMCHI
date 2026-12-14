"""Immutable experiment runs, input snapshots and linked CSV/JSON/NPZ results."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone, timedelta
from functools import wraps
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time

import numpy as np

sys.modules.setdefault("_ci_run_management", sys.modules[__name__])
_ACTIVE = ContextVar("experiment_run", default=None)
_LOCK = threading.RLock()  # Legacy scripts use cwd; serialize threads in this process.
SOURCE_ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS_ROOT = SOURCE_ROOT.parent / "experiment_runs"


def current_run():
    return _ACTIVE.get()


def _now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def _safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if is_dataclass(value) and not isinstance(value, type):
        return _safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
    for attempt in range(7):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 6:
                raise
            # Windows indexing/antivirus can briefly hold a just-written JSON.
            time.sleep(.02 * 2**attempt)


def _slug(value):
    result = re.sub(r"[^\w.-]+", "_", str(value), flags=re.UNICODE).strip(".")
    if not result or result in {".", ".."}:
        raise ValueError("Empty or invalid artifact name")
    return result


def _parameters(params):
    payloads = {"loaded", "state", "id2seq", "id2freq", "clusters", "X", "ids",
                "frequencies", "activities", "traces", "inputs"}
    result = {}
    for key, value in params.items():
        if key in payloads:
            result[key] = {"type": type(value).__name__,
                           "length": len(value) if hasattr(value, "__len__") else None,
                           "source": "see data_manifest.json input snapshots"}
        else:
            result[key] = _safe(value)
    return result


def _project_modules():
    seen = set()
    for module in list(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source or id(module) in seen:
            continue
        try:
            path = Path(source).resolve()
            if path.is_relative_to(SOURCE_ROOT) and not path.name.startswith("test_"):
                seen.add(id(module))
                yield module
        except (OSError, ValueError):
            continue


def _constants(namespace):
    return {key: _safe(value) for key, value in namespace.items()
            if key.isupper() and not key.startswith("_")
            and not inspect.isclass(value) and not inspect.ismodule(value)}


def _input_path(value, origin, source):
    path = Path(value)
    choices = [path] if path.is_absolute() else [origin / path, source.parent / path]
    if not path.is_absolute():
        choices.extend(parent / "data" / path.name for parent in source.parents)
    return next((p.resolve() for p in choices if p.is_file()), None)


class ExperimentRun:
    def __init__(self, experiment, config=None, *, runs_root=None):
        self.experiment = str(experiment)
        self.runs_root = Path(runs_root or DEFAULT_RUNS_ROOT).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        numbers = [int(match.group(1)) for path in self.runs_root.iterdir()
                   if (match := re.fullmatch(r"run_(\d+)", path.name))]
        number = max(numbers, default=0) + 1
        while True:
            self.path = self.runs_root / f"run_{number:03d}"
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                number += 1
        self.work = self.path / "_work"
        self.work.mkdir()
        self.rows = []
        self.manifest = {"run_id": self.path.name, "files": [], "datasets": {}, "seeds": []}
        self.hash_cache = {}
        self.started = _now()
        self.config = {"schema": "experiment-run-v1", "run_id": self.path.name,
                       "experiment": self.experiment, "started_at": self.started,
                       "config": _safe(config or {}), "argv": sys.argv,
                       "python": sys.version, "cwd_before_run": str(Path.cwd())}
        _json(self.path / "config.json", self.config)
        self.flush()
        self.status("running")

    def relative(self, path):
        return str(Path(path).resolve().relative_to(self.path))

    def status(self, state, error=None):
        _json(self.path / "status.json", {"status": state, "started_at": self.started,
                                         "updated_at": _now(), "error": error})

    def archive_file(self, path, role="input", dataset=None):
        path = Path(path).resolve()
        if not path.is_file():
            return None
        before = path.stat()
        key = (str(path), before.st_size, before.st_mtime_ns)
        digest = self.hash_cache.get(key)
        if digest is None:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Input changed while hashing: {path}")
            self.hash_cache[key] = digest
        record = {"path": str(path), "sha256": digest, "size_bytes": before.st_size,
                  "role": role, "dataset": dataset}
        # Original raw logs are referenced by hash; derived mutable inputs are snapshotted.
        if role != "raw_data":
            target = self.path / "_inputs" / (digest + path.suffix)
            if not target.exists():
                target.parent.mkdir(exist_ok=True)
                shutil.copy2(path, target)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        target.unlink()
                        raise RuntimeError(f"Input changed while copying: {path}")
            record["snapshot"] = self.relative(target)
        if record not in self.manifest["files"]:
            self.manifest["files"].append(record)
        return record

    def capture_dataset(self, dataset, *, graph_path=None, feature_path=None):
        dataset = _slug(dataset)
        folder = self.path / dataset
        folder.mkdir(exist_ok=True)
        product = self.work / "product"
        paths = [product / f"multi_view_features_{dataset}.npz",
                 product / f"clusters_variants_{dataset}.json",
                 product / f"centroids_result_{dataset}.json",
                 product / f"centroid_traces_{dataset}.xes",
                 product / f"multi_view_graph_{dataset}.npz"]
        if graph_path:
            paths.append(Path(graph_path))
        if feature_path:
            paths.append(Path(feature_path))
        inputs = [record for path in paths if (record := self.archive_file(path, "derived_input", dataset))]
        stats = {"actual_valid_traces": None, "unique_valid_trace_ids": None,
                 "representatives_per_subcluster": {}, "unique_representative_traces": None}
        features = Path(feature_path) if feature_path else paths[0]
        if features.is_file():
            with np.load(features, allow_pickle=True) as stored:
                if "real_ids" in stored.files:
                    ids = stored["real_ids"].tolist()
                    stats["actual_valid_traces"] = len(ids)
                    stats["unique_valid_trace_ids"] = len({str(tid) for tid in ids})
        if paths[2].is_file():
            with paths[2].open(encoding="utf-8") as stream:
                centroids = json.load(stream)
            stats["representatives_per_subcluster"] = {str(key): len(items) for key, items in centroids.items()}
            stats["unique_representative_traces"] = len({str(item[0]) for items in centroids.values() for item in items})
        if graph_path and Path(graph_path).is_file() and not features.is_file():
            with np.load(graph_path, allow_pickle=True) as graph:
                if "actual_valid_traces" in graph.files and int(graph["actual_valid_traces"].item()) >= 0:
                    stats["actual_valid_traces"] = int(graph["actual_valid_traces"].item())
                if "representative_counts_json" in graph.files and not paths[2].is_file():
                    stats["representatives_per_subcluster"] = json.loads(graph["representative_counts_json"].item())
        entry = self.manifest["datasets"].setdefault(dataset, {"steps": []})
        entry.update(stats)
        _json(folder / "data_manifest.json", entry)
        return stats, inputs

    def record_result(self, dataset, operation, params, result, *, seed=None, namespace=None,
                      graph_path=None, feature_path=None, error=None, before_inputs=None,
                      used_snapshot=None):
        dataset = _slug(dataset)
        entry = self.manifest["datasets"].setdefault(dataset, {"steps": []})
        index = len(entry["steps"]) + 1
        folder = self.path / dataset / f"step_{index:04d}_{_slug(operation)}"
        folder.mkdir(parents=True)  # Never overwrite an existing step.
        stats, inputs = self.capture_dataset(dataset, graph_path=graph_path, feature_path=feature_path)
        if used_snapshot:
            stats = {key: used_snapshot[key] for key in stats if key in used_snapshot}
            inputs = used_snapshot["inputs_after"]
            self.manifest["datasets"][dataset].update(stats)
        if isinstance(result, dict) and "representatives_per_subcluster" in result:
            stats["representatives_per_subcluster"] = result["representatives_per_subcluster"]
            stats["unique_representative_traces"] = None
            self.manifest["datasets"][dataset].update(stats)
        cfg = {"run_id": self.path.name, "dataset": dataset, "operation": operation,
               "seed": seed, "parameters": _parameters(params), "constants": _constants(namespace or {}),
               "status": "failed" if error else "partial" if (result.get("evaluation_status") if isinstance(result, dict) else getattr(result, "evaluation_status", None)) == "partial" else "complete",
               "error": error, "recorded_at": _now()}
        _json(folder / "config.json", cfg)
        input_arrays = {key: value for key, value in params.items() if isinstance(value, np.ndarray)}
        if input_arrays:
            np.savez_compressed(folder / "input_arrays.npz", **input_arrays)
            self.archive_file(folder / "input_arrays.npz", "experiment_input_arrays", dataset)
        _json(folder / "data_manifest.json", {**stats, "inputs_before": before_inputs or [], "inputs_after": inputs})
        records, arrays = _result_records(result)
        for row in records:
            row.update(run_id=self.path.name, dataset=dataset, seed=seed, operation=operation)
        _write_records(folder, "results", records, arrays)
        representative_rows = [{"subcluster": key, "representative_count": value}
                               for key, value in stats["representatives_per_subcluster"].items()]
        _write_records(folder, "representatives", representative_rows)
        paths = {"config_path": self.relative(folder / "config.json"),
                 "data_manifest_path": self.relative(folder / "data_manifest.json"),
                 "result_csv": self.relative(folder / "results.csv"),
                 "result_json": self.relative(folder / "results.json"),
                 "result_npz": self.relative(folder / "results.npz")}
        entry["steps"].append({"operation": operation, "seed": seed, **paths, **stats})
        if seed is not None and int(seed) not in self.manifest["seeds"]:
            self.manifest["seeds"].append(int(seed))
        for record in records or [{}]:
            scalars = {key: value for key, value in record.items()
                       if value is None or isinstance(value, (str, int, float, bool))}
            self.rows.append({**scalars, "run_id": self.path.name, "dataset": dataset,
                              "operation": operation, "seed": seed, **paths,
                              "actual_valid_traces": stats["actual_valid_traces"],
                              "status": cfg["status"], "error": error})
        _json(self.path / dataset / "data_manifest.json", entry)
        self.flush()
        return folder

    def flush(self):
        _json(self.path / "data_manifest.json", self.manifest)
        _write_records(self.path, "summary", self.rows)

    def collect_tables(self):
        """Link legacy raw/aggregate report numbers to their source CSV row."""
        for source in sorted(self.work.rglob("*.csv")):
            with source.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                # Ignore non-tabular or empty compatibility files.
                if not reader.fieldnames:
                    continue
                if {"trace_id", "cluster_label"}.issubset(reader.fieldnames):
                    # Preserve case-level assignments as artifacts, not millions of
                    # rows in a table intended for experiment-level quality scores.
                    continue
                records = []
                for index, row in enumerate(reader, 1):
                    if None in row:
                        raise ValueError(f"Malformed CSV output: {source}, row {index}")
                    parsed = {}
                    for key, value in row.items():
                        if value is None or value == "":
                            parsed[key] = None
                        else:
                            try:
                                parsed[key] = _safe(json.loads(value))
                            except (ValueError, TypeError):
                                parsed[key] = value
                    parsed.update(source_csv=self.relative(source), source_row=index,
                                  run_id=self.path.name, config_path="config.json",
                                  operation="report_table")
                    parsed.setdefault("dataset", parsed.get("Dataset", "All_datasets"))
                    records.append(parsed)
                target = self.path / "_tables" / source.relative_to(self.work).with_suffix("")
                _write_records(target, "results", records)
                for record in records:
                    self.rows.append({**record, "result_json": self.relative(target / "results.json"),
                                      "result_npz": self.relative(target / "results.npz")})


def _result_records(result):
    arrays = {}
    if hasattr(result, "to_dict") and hasattr(result, "columns"):
        return [_safe(row) for row in result.to_dict(orient="records")], arrays
    if is_dataclass(result) and not isinstance(result, type):
        result = asdict(result)
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                arrays[_slug(key)] = value if value.dtype != object else value.astype(str)
        return [_safe(result)], arrays
    if isinstance(result, (tuple, list)):
        if len(result) == 2 and all(isinstance(value, np.ndarray) for value in result):
            arrays = {"embedding": result[0], "cluster_pred": result[1]}
            return [{"embedding_shape": list(result[0].shape), "cluster_pred_shape": list(result[1].shape)}], arrays
        if (len(result) == 2 and isinstance(result[0], np.ndarray)
                and isinstance(result[1], list) and all(isinstance(tid, str) for tid in result[1])):
            arrays = {"features": result[0], "trace_ids": np.asarray(result[1], dtype=str)}
            return [{"num_original_traces": len(result[1]), "feature_shape": list(result[0].shape)}], arrays
        rows = []
        for index, value in enumerate(result):
            if isinstance(value, np.ndarray):
                arrays[f"array_{index}"] = value
            elif is_dataclass(value) and not isinstance(value, type):
                rows.append(_safe(asdict(value)))
            elif isinstance(value, dict):
                rows.append(_safe(value))
        return rows or [{"result": _safe(result)}], arrays
    return [{"result": _safe(result)}], arrays


def _write_records(folder, stem, records, arrays=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = _safe(records)
    _json(folder / f"{stem}.json", records)
    fields = list(dict.fromkeys(key for row in records for key in row)) or ["status"]
    with (folder / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    columns = {}
    column_names = {}
    for index, name in enumerate(fields):
        key = f"column_{index:03d}"
        values = [row.get(name) for row in records]
        if all(value is None or isinstance(value, (int, float, bool)) for value in values):
            columns[key] = np.asarray([np.nan if value is None else value for value in values], dtype=float)
        else:
            columns[key] = np.asarray([json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                                       else "" if value is None else str(value) for value in values], dtype=str)
        column_names[name] = key
    np.savez_compressed(folder / f"{stem}.npz",
                       records_json=np.array(json.dumps(records, ensure_ascii=False)),
                       columns_json=np.array(json.dumps(column_names, ensure_ascii=False)),
                       **columns, **(arrays or {}))


def _dataset(params, namespace):
    for key in ("dataset_name", "ds_name", "dataset", "ds"):
        value = params.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and "name" in value:
            return value["name"]
    return namespace.get("DATASET_NAME")


def record_step(function):
    signature = inspect.signature(function)
    @wraps(function)
    def wrapped(*args, **kwargs):
        run = current_run()
        if run is None:
            return function(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        dataset = _dataset(params, function.__globals__)
        if dataset is None:
            return function(*args, **kwargs)
        dataset = _slug(dataset)
        seed = params.get("seed", function.__globals__.get("SEED", function.__globals__.get("BASE_SEED")))
        graph_path = params.get("graph_path") or params.get("output_path")
        feature_path = params.get("feature_path")
        _, before = run.capture_dataset(dataset, graph_path=graph_path, feature_path=feature_path)
        first_child = len(run.manifest["datasets"][dataset]["steps"])
        for key in ("RAW_XES_PATH", "raw_path", "dataset_path", "file_path", "filename", "xes_path", "labels_path", "feature_path"):
            value = params.get(key)
            if isinstance(value, (str, Path)) and Path(value).is_file():
                role = "external_labels" if key == "labels_path" else "feature_input" if key == "feature_path" else "raw_data"
                run.archive_file(value, role, dataset)
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            run.record_result(dataset, function.__name__, params, None, seed=seed,
                              namespace=function.__globals__, graph_path=graph_path, feature_path=feature_path,
                              error=f"{type(error).__name__}: {error}", before_inputs=before)
            raise
        # The model's NPZ contains scalar metrics absent from its tuple return.
        if function.__name__ == "train_dataset":
            result_file = Path(params.get("result_dir", "result")) / f"cluster_result_{dataset}.npz"
            if result_file.is_file():
                with np.load(result_file, allow_pickle=True) as stored:
                    summary = {name: stored[name].item() for name in stored.files if stored[name].ndim == 0}
                    summary.update(embedding=stored["embedding"].copy(), cluster_pred=stored["cluster_pred"].copy())
                run.archive_file(result_file, "training_result", dataset)
            else:
                summary = result
        else:
            summary = result
        if isinstance(result, dict) and "seed" in result:
            seed = result["seed"]
        # Variant runners may restore shared centroid files in a finally block.
        # Their reported metrics must keep the snapshot from the actual trainer.
        children = run.manifest["datasets"][dataset]["steps"][first_child:]
        trainers = [child for child in children if child["operation"] in
                    {"train_dataset", "train_one", "train_with_custom_constraints"}]
        used_snapshot = None
        if trainers:
            used_path = run.path / trainers[-1]["data_manifest_path"]
            with used_path.open(encoding="utf-8") as stream:
                used_snapshot = json.load(stream)
        run.record_result(dataset, function.__name__, params, summary, seed=seed,
                          namespace=function.__globals__, graph_path=graph_path, feature_path=feature_path, before_inputs=before,
                          used_snapshot=used_snapshot)
        return result
    return wrapped


def managed_experiment(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        if current_run() is not None:
            return function(*args, **kwargs)
        with _LOCK:
            origin = Path.cwd().resolve()
            source = Path(inspect.unwrap(function).__code__.co_filename).resolve()
            changes = []
            modules = list(_project_modules())
            config = {"entrypoint": f"{source.name}:{function.__name__}",
                      "arguments": _safe(inspect.signature(function).bind(*args, **kwargs).arguments),
                      "modules": {module.__name__: _constants(vars(module)) for module in modules}}
            run = ExperimentRun(config["entrypoint"], config)
            wrapped.last_run_dir = run.path
            token = _ACTIVE.set(run)
            try:
                # Restore mutable experiment constants after this invocation, including
                # output paths changed by sensitivity runners and graph vocabularies.
                for module in modules:
                    for key, value in list(vars(module).items()):
                        if key.isupper() and not key.startswith("_"):
                            changes.append((vars(module), key, value))
                # Source copies make the exact implementation available with every run.
                source_manifest = []
                for file in SOURCE_ROOT.rglob("*"):
                    include = file.suffix == ".py" or (any(name in file.parts for name in ("mtc_reference", "entroclus")) and file.suffix in {".txt", ".json", ".md"})
                    if file.is_file() and include and not file.name.startswith("test_") and "__pycache__" not in file.parts:
                        target = run.path / "source" / file.relative_to(SOURCE_ROOT)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, target)
                        source_manifest.append({"path": run.relative(target),
                                                "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
                _json(run.path / "source_manifest.json", source_manifest)
                for module in modules:
                    namespace = vars(module)
                    module_source = Path(module.__file__).resolve()
                    datasets = namespace.get("DATASETS")
                    if isinstance(datasets, (list, dict)):
                        def resolve(value, dataset=None):
                            if isinstance(value, dict):
                                name = value.get("name", dataset)
                                return {key: resolve(item, key if str(key).startswith("Dataset") else name)
                                        for key, item in value.items()}
                            if isinstance(value, list):
                                return [resolve(item, dataset) for item in value]
                            if isinstance(value, str) and value.lower().endswith((".xes", ".csv", ".npz")):
                                path = _input_path(value, origin, module_source)
                                if path:
                                    run.archive_file(path, "raw_data", dataset)
                                    return str(path)
                            return value
                        changes.append((namespace, "DATASETS", datasets))
                        namespace["DATASETS"] = resolve(datasets)
                    for key in ("RAW_XES_PATH", "RAW_LOG_PATH"):
                        value = namespace.get(key)
                        if isinstance(value, (str, Path)) and (path := _input_path(value, origin, module_source)):
                            changes.append((namespace, key, value))
                            namespace[key] = str(path)
                            run.archive_file(path, "raw_data", namespace.get("DATASET_NAME"))
                # Reuse inputs by copying them, never by linking mutable historical files.
                products = [origin / "product", source.parent / "product", SOURCE_ROOT / "product"]
                product = run.work / "product"
                product.mkdir()
                for candidate in products:
                    if candidate.is_dir():
                        for file in candidate.iterdir():
                            if file.is_file() and file.suffix in {".npz", ".json", ".xes"} and not (product / file.name).exists():
                                shutil.copy2(file, product / file.name)
                # Analysis-only consistency runs may consume previous cluster results as inputs.
                if source.name == "constraint_consistency_replacement.py":
                    result_input = origin / "result"
                    (run.work / "result").mkdir(exist_ok=True)
                    for file in result_input.glob("cluster_result_*.npz"):
                        shutil.copy2(file, run.work / "result" / file.name)
                        run.archive_file(file, "prior_result")
                for module in modules:
                    namespace = vars(module)
                    if "GLOBAL_VOCAB_HASH" in namespace:
                        namespace["GLOBAL_VOCAB_HASH"] = None
                        namespace["GLOBAL_VOCAB_DATASETS"] = ()
                    for key, value in list(vars(module).items()):
                        if key.endswith("_DIR") and isinstance(value, (str, Path)) and not key.startswith(("RAW", "DATA", "SOURCE", "DEFAULT_RUNS")):
                            path = Path(value)
                            if not path.is_absolute():
                                (run.work / path).mkdir(parents=True, exist_ok=True)
                # Make explicit input filenames independent of the working directory.
                bound = inspect.signature(function).bind(*args, **kwargs)
                for key in ("graph_path", "raw_path", "xes_path", "dataset_path", "filename", "labels_path", "feature_path"):
                    value = bound.arguments.get(key)
                    if isinstance(value, (str, Path)) and (path := _input_path(value, origin, source)):
                        bound.arguments[key] = str(path)
                if "result_dir" in bound.arguments:
                    bound.arguments["result_dir"] = str(run.work / "result")
                os.chdir(run.work)
                run.flush()
                result = function(*bound.args, **bound.kwargs)
                run.status("partial" if any(row.get("status") in {"failed", "partial"} for row in run.rows) else "complete")
                return result
            except BaseException as error:
                run.status("failed", f"{type(error).__name__}: {error}")
                raise
            finally:
                try:
                    run.collect_tables()
                    run.flush()
                    # Index generated outputs, including custom trainers and plots.
                    artifacts = []
                    for file in run.work.rglob("*"):
                        if file.is_file() and file.suffix.lower() in {".csv", ".json", ".jsonl", ".npz", ".png", ".pdf", ".tex", ".pnml", ".npy", ".pt"}:
                            with file.open("rb") as stream:
                                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                            artifacts.append({"path": run.relative(file), "sha256": digest, "size_bytes": file.stat().st_size})
                    _json(run.path / "artifacts.json", artifacts)
                except BaseException as finalization_error:
                    run.status("failed", f"Finalization failed: {type(finalization_error).__name__}: {finalization_error}")
                    raise
                finally:
                    os.chdir(origin)
                    for namespace, key, value in reversed(changes):
                        namespace[key] = value
                    _ACTIVE.reset(token)
                    print(f"Experiment archived: {run.path}")
    return wrapped
