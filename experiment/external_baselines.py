"""Four default external baselines; MTC remains an explicit optional method.

All training labels refer to the identical original-case population. No baseline
uses DMCHI hyper-instances, GAT encoders, business constraints, or reconstruction
losses from DMCHI. Resource failures are explicit results, never smaller samples.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import torch
import sklearn
import scipy
import pm4py
import Levenshtein

from baselines.deep_clustering import DECConfig, MTCConfig, fit_dec, fit_mtc, MTCBudgetExceeded, check_mtc_budget
from baselines.sequence_kmedoids import fit_sequence_kmedoids, DistanceBudgetExceeded
from baselines.entropic import fit_entropic
import population
import trace_evaluation as evaluation
from run_management import managed_experiment, record_step

DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]
METHODS = {"concat": "FC-KMeans", "kmedoids": "Sequence K-medoids",
           "mtc": "MTC", "dec": "DEC", "entropic": "Entropic Clustering"}
DEFAULT_METHODS = ("concat", "kmedoids", "dec", "entropic")
OUT_DIR = Path("result/external_baselines")
SEEDS = (42, 43, 44, 45, 46)


@dataclass(frozen=True)
class BaselineConfig:
    n_clusters: int = 5
    seeds: tuple = SEEDS
    methods: tuple = DEFAULT_METHODS
    max_cases: int | None = None
    population_seed: int = 42
    n_init: int = 10
    device: str = "auto"
    pam_max_iter: int = 100
    distance_memory_gib: float = 2.0
    dec: DECConfig = field(default_factory=DECConfig)
    mtc: MTCConfig = field(default_factory=MTCConfig)


def save_json(path, value):
    def safe(item):
        if isinstance(item, np.generic):
            return safe(item.item())
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, dict):
            return {str(key): safe(value) for key, value in item.items()}
        if isinstance(item, (tuple, list)):
            return [safe(value) for value in item]
        return item
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_tables(folder, name, rows):
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    frame.to_json(folder / f"{name}.json", orient="records", force_ascii=False, indent=2)
    arrays = {column: frame[column].to_numpy(dtype=str) if frame[column].dtype == object
              else frame[column].to_numpy() for column in frame.columns}
    np.savez_compressed(folder / f"{name}.npz", **arrays)


def load_inputs(ds_name, raw_path, config):
    path = population.prepare_dataset(ds_name, raw_path, max_cases=config.max_cases,
                                      population_seed=config.population_seed)
    with np.load(path, allow_pickle=True) as stored:
        ids = stored["real_ids"].astype(str).tolist()
        views = [np.asarray(stored[key], dtype=np.float32) for key in ("cf_features", "org_features", "per_features")]
        sequences = [tuple(sequence) for sequence in stored["activities"].tolist()]
        scope = json.loads(stored["population_config_json"].item())
    if len(ids) != len(set(ids)) or not config.n_clusters < len(ids):
        raise ValueError("Unique original IDs and more original cases than K are required")
    if any(view.shape[0] != len(ids) or not np.isfinite(view).all() for view in views):
        raise ValueError("Invalid original trace feature matrices")
    # Independent, documented per-view standardization; concatenate without a
    # learned fusion network, dimensionality reduction, or DMCHI embeddings.
    standardized = [StandardScaler().fit_transform(view).astype(np.float32) for view in views if view.shape[1]]
    X = np.hstack(standardized)
    return {"ids": ids, "X": X, "sequences": sequences, "raw_path": str(Path(raw_path).resolve()),
            "feature_path": str(path.resolve()), "population": scope, "view_dimensions": [view.shape[1] for view in views]}


def native_mtc_profiles(inputs, output_dir):
    source = Path(inputs["raw_path"])
    stat = source.stat()
    traces = evaluation._load_log(str(source), stat.st_size, stat.st_mtime_ns)
    counters = [[], [], []]  # Native MTC order: resource, activity, direct transition.
    for tid in inputs["ids"]:
        trace = traces[tid]
        resources = Counter(str(event["org:resource"]) for event in trace
                            if event.get("org:resource") is not None and str(event["org:resource"]) != "")
        activities = [str(event.get("concept:name", "__MTC_MISSING_ACTIVITY__")) for event in trace]
        counters[0].append(resources)
        counters[1].append(Counter(activities))
        counters[2].append(Counter(zip(activities, activities[1:])))
    matrices, vocabularies = [], []
    for counter_list in counters:
        vocabulary = sorted({token for counter in counter_list for token in counter})
        if not vocabulary:
            vocabulary = ["__ALL_ZERO_VIEW__"]
        lookup = {token: index for index, token in enumerate(vocabulary)}
        rows, columns, values = [], [], []
        for row, counts in enumerate(counter_list):
            for token, count in counts.items():
                rows.append(row); columns.append(lookup[token]); values.append(count)
        matrices.append(sparse.csr_matrix((values, (rows, columns)), shape=(len(inputs["ids"]), len(vocabulary)), dtype=np.float32))
        vocabularies.append(vocabulary)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    description = {"views": ["resource_frequency", "activity_frequency", "direct_transition_frequency"],
                   "vocabularies": vocabularies, "trace_ids": inputs["ids"],
                   "timestamp_order": "stable_ascending_missing_last", "missing_resource": "omit",
                   "transition_tokens": "ordered_activity_pairs", "normalization": "none_as_supplied_MTC_source"}
    save_json(directory / "mtc_profiles.json", description)
    for index, matrix in enumerate(matrices):
        sparse.save_npz(directory / f"mtc_view_{index}.npz", matrix)
    return matrices


def summarize(rows, seeds):
    frame = pd.DataFrame(rows)
    output = []
    for (dataset, method), group in frame.groupby(["dataset", "method"], sort=False):
        row = {"dataset": dataset, "method": method, "expected_seeds": len(seeds),
               "finished_seeds": int((group["status"] == "complete").sum()),
               "all_seeds_complete": len(group) == len(seeds) and bool((group["status"] == "complete").all())}
        for metric in evaluation.CORE_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            good = np.isfinite(values.to_numpy(dtype=float)) & (group["status"].to_numpy() == "complete")
            row[f"{metric}_valid_seeds"] = int(good.sum())
            complete = len(group) == len(seeds) and bool(good.all())
            row[f"{metric}_mean"] = float(values.mean()) if complete else None
            row[f"{metric}_std"] = float(values.std(ddof=1)) if complete and len(seeds) > 1 else None
        output.append(row)
    return pd.DataFrame(output)


@record_step
def run_method(ds_name, method, seed, inputs, config):
    name = METHODS[method]
    if method == "mtc" and config.mtc.spectral_mode != "source_detached":
        name = "MTC (soft-adjacency correction)"
    directory = OUT_DIR / ds_name / method / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    effective = {"method": name, "seed": seed, "requested_clusters": config.n_clusters,
                 "population": inputs["population"], "feature_path": inputs["feature_path"],
                 "raw_path": inputs["raw_path"], "parameters": asdict(config),
                 "training_view_dimensions": inputs["view_dimensions"], "evaluation_protocol": asdict(evaluation.PROTOCOL)}
    effective["versions"] = {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                             "sklearn": sklearn.__version__, "scipy": scipy.__version__,
                             "pm4py": pm4py.__version__, "Levenshtein": Levenshtein.__version__}
    source_manifest = Path(__file__).parent / "baselines/mtc_reference/source_manifest.json"
    if method == "mtc" and source_manifest.is_file():
        effective["mtc_source"] = json.loads(source_manifest.read_text(encoding="utf-8"))
    if method == "entropic":
        effective["entropic"] = {"variant": "regular", "initialization": "++", "opt": "trace",
                                 "variant_order": "descending_frequency_then_token_tuple"}
        effective["entropic_source"] = json.loads((Path(__file__).parent /
            "baselines/entroclus/source_manifest.json").read_text(encoding="utf-8"))
    save_json(directory / "config.json", effective)
    row = {"dataset": ds_name, "method": name, "seed": seed, "status": "running",
           "evaluation_status": "partial", "valid_cases": len(inputs["ids"]),
           "requested_clusters": config.n_clusters, "population_sha256": inputs["population"]["trace_ids_sha256"],
           "result_path": str(directory / "result.npz"), "config_path": str(directory / "config.json"),
           **{metric: None for metric in evaluation.CORE_METRICS}}
    history_path = directory / "history.jsonl"
    history_path.touch(exist_ok=False)
    def progress(entry):
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        if entry.get("epoch", 0) in (1,) or (entry.get("epoch", 0) and entry["epoch"] % 200 == 0):
            print(f"{ds_name} | {name} | seed={seed} | {entry.get('stage')} epoch={entry.get('epoch')}", flush=True)
    started = time.perf_counter()
    details = {}
    labels = None
    try:
        if method == "concat":
            model = KMeans(config.n_clusters, random_state=seed, n_init=config.n_init)
            labels = model.fit_predict(inputs["X"])
            details = {"cluster_centers": model.cluster_centers_, "objective": model.inertia_,
                       "history": [{"stage": "kmeans", "iterations": model.n_iter_, "inertia": model.inertia_}]}
            progress(details["history"][0])
        elif method == "kmedoids":
            labels, details = fit_sequence_kmedoids(inputs["sequences"], config.n_clusters, seed=seed,
                output_dir=directory, max_iter=config.pam_max_iter, distance_bytes=int(config.distance_memory_gib * 1024**3), progress=progress)
        elif method == "dec":
            labels, details = fit_dec(inputs["X"], config.n_clusters, seed=seed, config=config.dec, device=config.device, progress=progress)
        elif method == "entropic":
            labels, details = fit_entropic(inputs["sequences"], config.n_clusters, seed=seed, progress=progress)
        elif method == "mtc":
            # Reject impossible native dense allocations before even preparing views.
            check_mtc_budget(len(inputs["ids"]), [1, 1, 1], config.mtc)
            if "mtc_views" not in inputs:
                inputs["mtc_views"] = native_mtc_profiles(inputs, OUT_DIR / ds_name / "prepared")
            labels, details = fit_mtc(inputs["mtc_views"], config.n_clusters, seed=seed, config=config.mtc, device=config.device, progress=progress)
        else:
            raise ValueError(f"Unknown method: {method}")
        labels = np.asarray(labels, dtype=np.int64)
        if labels.shape != (len(inputs["ids"]),):
            raise ValueError("Baseline must return one final label per original case")
        row["training_seconds"] = time.perf_counter() - started
        row["realized_clusters"] = len(np.unique(labels))
        if row["realized_clusters"] != config.n_clusters:
            row.update(status="degenerate_clustering", error="The method did not realize the common target K")
        else:
            mapping = dict(zip(inputs["ids"], map(int, labels)))
            metrics = evaluation.evaluate_original_traces(ds_name, mapping, method=name, seed=seed,
                output_dir=directory / "evaluation", raw_path=inputs["raw_path"], feature_path=inputs["feature_path"])
            row.update({key: metrics[key] for key in evaluation.CORE_METRICS})
            row.update(status=metrics["evaluation_status"], evaluation_status=metrics["evaluation_status"],
                       ch=metrics["ch"], db=metrics["db"], evaluation_dir=metrics["evaluation_dir"])
    except (MTCBudgetExceeded, DistanceBudgetExceeded) as error:
        row.update(status="resource_exceeded", error=str(error))
    except (MemoryError, torch.cuda.OutOfMemoryError) as error:
        row.update(status="out_of_memory", error=f"{type(error).__name__}: {error}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
    row["total_seconds"] = time.perf_counter() - started
    arrays = {"trace_ids": np.asarray(inputs["ids"], dtype=str), "result_json": np.array(json.dumps(row, ensure_ascii=False)),
              "config_json": np.array(json.dumps(effective, ensure_ascii=False))}
    if labels is not None:
        arrays["cluster_pred"] = labels
        pd.DataFrame({"trace_id": inputs["ids"], "cluster_label": labels}).to_csv(directory / "trace_labels.csv", index=False)
    for key, value in details.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
    arrays.update({key: np.nan if value is None else value for key, value in row.items() if value is None or isinstance(value, (str, int, float, bool))})
    np.savez_compressed(directory / "result.npz", **arrays)
    if "state_dict" in details:
        torch.save(details["state_dict"], directory / "model.pt")
    save_json(directory / "algorithm.json", {key: value for key, value in details.items()
                                             if not isinstance(value, np.ndarray) and key != "state_dict"})
    save_tables(directory, "metrics", [row])
    print(f"{ds_name} | {name} | seed={seed} | {evaluation.core_text(row)} | status={row['status']}", flush=True)
    if row["status"] in {"resource_exceeded", "out_of_memory", "failed"}:
        print(row.get("error", ""), flush=True)
    return row


@managed_experiment
def run(config=None, dataset_names=None):
    config = config or BaselineConfig()
    if config.n_clusters < 2 or not config.seeds or len(set(config.seeds)) != len(config.seeds):
        raise ValueError("Require K>=2 and distinct nonempty seeds")
    if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in config.seeds):
        raise ValueError("Seeds must be integers in [0, 2**32)")
    if not config.methods or len(set(config.methods)) != len(config.methods) or set(config.methods) - set(METHODS):
        raise ValueError("Unknown, empty or duplicate baseline methods")
    if config.pam_max_iter < 1 or config.n_init < 1:
        raise ValueError("PAM iterations and KMeans initialization count must be positive")
    if any(not np.isfinite(value) or value <= 0 for value in
           (config.distance_memory_gib, config.mtc.memory_gib)):
        raise ValueError("Distance and MTC memory budgets must be finite and positive")
    if any(value < 1 for value in (config.dec.pretrain_epochs, config.dec.epochs,
                                  config.mtc.pretrain_epochs, config.mtc.epochs)):
        raise ValueError("Pretraining and optimization epochs must be positive")
    names = set(dataset_names or [dataset["name"] for dataset in DATASETS])
    if names - {dataset["name"] for dataset in DATASETS}:
        raise ValueError("Unknown datasets")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OUT_DIR / "experiment_config.json", asdict(config))
    rows = []
    for dataset in DATASETS:
        if dataset["name"] not in names:
            continue
        print(f"Preparing common original-case population: {dataset['name']}", flush=True)
        inputs = load_inputs(dataset["name"], dataset["path"], config)
        for method in config.methods:
            for seed in config.seeds:
                rows.append(run_method(dataset["name"], method, seed, inputs, config))
                save_tables(OUT_DIR, "baseline_raw", rows)
                save_tables(OUT_DIR, "baseline_summary", summarize(rows, config.seeds))
        save_tables(OUT_DIR / dataset["name"], "metrics", [row for row in rows if row["dataset"] == dataset["name"]])
        del inputs
    summary = summarize(rows, config.seeds)
    visible = ["dataset", "method", "finished_seeds", "expected_seeds"] + [f"{metric}_{stat}"
               for metric in evaluation.CORE_METRICS for stat in ("mean", "std")]
    print(summary[visible].to_string(index=False), flush=True)
    return pd.DataFrame(rows), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=[dataset["name"] for dataset in DATASETS])
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(DEFAULT_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--population-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pam-max-iter", type=int, default=100)
    parser.add_argument("--distance-memory-gib", type=float, default=2.)
    parser.add_argument("--dec-pretrain-epochs", type=int, default=50)
    parser.add_argument("--dec-epochs", type=int, default=100)
    parser.add_argument("--mtc-pretrain-epochs", type=int, default=2000)
    parser.add_argument("--mtc-epochs", type=int, default=400)
    parser.add_argument("--mtc-memory-gib", type=float, default=16.)
    parser.add_argument("--mtc-spectral-mode", choices=["soft_adjacency", "source_detached"], default="source_detached")
    args = parser.parse_args()
    config = BaselineConfig(n_clusters=args.clusters, seeds=tuple(args.seeds), methods=tuple(args.methods),
        max_cases=args.max_cases, population_seed=args.population_seed, device=args.device,
        pam_max_iter=args.pam_max_iter, distance_memory_gib=args.distance_memory_gib,
        dec=DECConfig(pretrain_epochs=args.dec_pretrain_epochs, epochs=args.dec_epochs),
        mtc=MTCConfig(pretrain_epochs=args.mtc_pretrain_epochs, epochs=args.mtc_epochs,
                      memory_gib=args.mtc_memory_gib, spectral_mode=args.mtc_spectral_mode))
    run(config=config, dataset_names=args.datasets)


if __name__ == "__main__":
    main()
