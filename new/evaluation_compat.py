"""Keep the original-trace evaluator compatible across deployed metadata APIs."""
import inspect
import json
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))

import numpy as np
import trace_evaluation
from run_management import _json


def backend_info():
    function = trace_evaluation.evaluate_original_traces
    signature = inspect.signature(function)
    # Bind without executing: fail once before expensive preprocessing for an
    # incompatible scoring API. dataset_label is metadata, not a scoring option.
    signature.bind("Dataset1", {}, method="preflight", seed=42, output_dir="unused", raw_path="unused")
    try:
        source = inspect.getsourcefile(function)
    except (TypeError, OSError):
        source = None
    supports_label = "dataset_label" in signature.parameters
    return {"module": function.__module__ if hasattr(function, "__module__") else None,
            "source_path": str(Path(source).resolve()) if source else None,
            "signature": str(signature), "supports_dataset_label": supports_label,
            "dataset_label_handling": "native" if supports_label else "legacy_metadata_adapter"}


def evaluate(dataset_id, trace_labels, *, dataset_label=None, **kwargs):
    info = backend_info()
    supports_label = info["supports_dataset_label"]
    call = dict(kwargs)
    if dataset_label is not None and supports_label:
        call["dataset_label"] = dataset_label
    # Never catch/retry TypeError here: an error inside the actual miner/scorer
    # must remain an error and must not cause a second evaluation.
    result = trace_evaluation.evaluate_original_traces(dataset_id, trace_labels, **call)
    if dataset_label is None or supports_label:
        return result
    result = dict(result)
    result.update(dataset=dataset_label, dataset_id=dataset_id)
    folder = Path(kwargs["output_dir"])
    update_artifacts(folder, {"dataset": dataset_label, "dataset_id": dataset_id},
                     extra={"dataset_label_adapter": "legacy_evaluator_metadata_only"})
    _json(folder / "evaluation_adapter.json", {**info, "dataset": dataset_label, "dataset_id": dataset_id,
        "operation": "dataset display metadata only; labels, population, miner and metric definitions unchanged"})
    return result


def update_artifacts(folder, metadata, extra=None):
    """Rebind display/run metadata after an exact evaluation-cache hit."""
    folder = Path(folder)
    changes = {**metadata, **(extra or {})}
    for name in ("config.json", "metrics.json"):
        path = folder / name
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload.update(changes)
            _json(path, payload)
    path = folder / "metrics.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = list(reader.fieldnames or []), list(reader)
        for key in changes:
            if key not in fields:
                fields.append(key)
        for row in rows:
            row.update(changes)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    path = folder / "metrics.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            arrays = {name: stored[name].copy() for name in stored.files}
        arrays.update({key: np.array(value) for key, value in changes.items()})
        np.savez_compressed(path, **arrays)
