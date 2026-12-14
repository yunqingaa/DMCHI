"""Weight sensitivity, final-center ablation, and candidate-assignment ablation."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

SOURCE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE_DIR))
spec = importlib.util.spec_from_file_location("_similarity_experiment_pipeline", SOURCE_DIR / "main.py")
pipeline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipeline
spec.loader.exec_module(pipeline)

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from similarity_clustering import CENTER_METHODS, fuse_similarities

DATASETS = pipeline.DATASETS
OUT_DIR = Path("result/similarity_experiments")
STUDIES = ("weights", "centers", "assignment")
REFERENCE_WEIGHTS = (.8, .1, .1)


@dataclass(frozen=True)
class ExperimentConfig:
    base: pipeline.Config = pipeline.Config(view_weights=REFERENCE_WEIGHTS)
    studies: tuple = STUDIES
    weight_grid: tuple | None = None
    simplex_step: float | None = None
    center_methods: tuple = CENTER_METHODS
    candidate_ks: tuple = (5,)


def weight_grid(custom=None, simplex_step=None):
    if custom is not None and simplex_step is not None:
        raise ValueError("Choose a custom weight grid or a simplex step, not both")
    values = []
    if custom is not None:
        values.extend(custom)
    elif simplex_step is not None:
        if not np.isfinite(simplex_step) or not 0 < simplex_step <= 1:
            raise ValueError("Simplex step must be finite, in (0,1]")
        divisions = int(round(1 / simplex_step))
        if abs(divisions * simplex_step - 1) > 1e-9:
            raise ValueError("Simplex step must divide 1 exactly (e.g. .1, .2 or .25)")
        values.extend((i / divisions, j / divisions, (divisions-i-j) / divisions)
                      for i in range(divisions+1) for j in range(divisions-i+1))
    else:
        values.extend((cf, (1-cf)/2, (1-cf)/2) for cf in (0., .2, .4, .6, .7, .8, .9, 1.))
        values.extend(((.1, .8, .1), (.1, .1, .8), (.8, .2, 0.), (.8, 0., .2)))
    values.extend((REFERENCE_WEIGHTS, (1/3, 1/3, 1/3)))
    unique = {}
    for weights in values:
        _, normalized = fuse_similarities([np.eye(1)] * 3, weights)
        key = tuple(np.round(normalized, 12))
        canonical = np.asarray(key, dtype=float)
        canonical /= canonical.sum()
        unique.setdefault(key, tuple(float(value) for value in canonical))
    return tuple(unique.values())


def variants(config):
    result = []
    if "weights" in config.studies:
        for weights in weight_grid(config.weight_grid, config.simplex_step):
            digest = hashlib.sha256(json.dumps(weights).encode()).hexdigest()[:10]
            label = f"CF={weights[0]:.4g}, Org={weights[1]:.4g}, Per={weights[2]:.4g}"
            result.append(("weights", f"weights_{digest}", label,
                           replace(config.base, view_weights=weights, center_method="pam", assignment_mode="neighbors")))
    if "centers" in config.studies:
        for method in config.center_methods:
            result.append(("centers", method, method,
                replace(config.base, view_weights=REFERENCE_WEIGHTS, center_method=method, assignment_mode="neighbors")))
    if "assignment" in config.studies:
        result.append(("assignment", "all_centers", "all centers",
            replace(config.base, view_weights=REFERENCE_WEIGHTS, center_method="pam", assignment_mode="all")))
        for k in config.candidate_ks:
            result.append(("assignment", f"neighbors_k{k}", f"top-{k} neighbors + fallback",
                replace(config.base, view_weights=REFERENCE_WEIGHTS, center_method="pam", assignment_mode="neighbors", candidate_k=k)))
    return result


def summarize(rows, seeds):
    output = []
    for (dataset, study, variant), group in pd.DataFrame(rows).groupby(["dataset", "study", "variant"], sort=False):
        row = pipeline.summarize(group.to_dict("records"), seeds).iloc[0].to_dict()
        row.update(study=study, variant=variant, variant_label=group.variant_label.iloc[0])
        for key in ("weight_cf", "weight_org", "weight_per", "center_method", "assignment_mode", "candidate_k"):
            row[key] = group[key].iloc[0]
        valid = group[group.status == "complete"]
        for key in ("clustering_seconds", "center_selection_seconds", "candidate_selection_seconds", "assignment_seconds",
                    "evaluation_seconds", "fallback_rate", "average_candidate_centers", "objective"):
            values = pd.to_numeric(valid[key], errors="coerce") if key in valid else pd.Series(dtype=float)
            ready = bool(row["all_seeds_complete"]) and len(values) == len(seeds) and bool(np.isfinite(values).all())
            row[f"{key}_mean"] = float(values.mean()) if ready else None
            row[f"{key}_std"] = float(values.std(ddof=1)) if ready and len(seeds) > 1 else None
        output.append(row)
    return pd.DataFrame(output)


def assignment_comparisons(rows):
    frame = pd.DataFrame(rows)
    if frame.empty or "assignment" not in set(frame.study):
        return pd.DataFrame()
    output = []
    for (dataset, seed), group in frame[frame.study == "assignment"].groupby(["dataset", "seed"], sort=False):
        baseline = group[group.variant == "all_centers"]
        base = baseline.iloc[0] if len(baseline) else None
        for _, candidate in group[group.variant != "all_centers"].iterrows():
            row = {"dataset": dataset, "seed": seed, "variant": candidate.variant, "status": "unavailable"}
            if base is not None and base.status == "complete" and candidate.status == "complete":
                with np.load(base.result_path) as direct, np.load(candidate.result_path) as filtered:
                    if (direct["similarity_sha256"].item() != filtered["similarity_sha256"].item()
                            or not np.array_equal(direct["medoid_indices"], filtered["medoid_indices"])
                            or not np.array_equal(direct["trace_ids"], filtered["trace_ids"])
                            or not np.array_equal(direct["node_cluster_ids"], filtered["node_cluster_ids"])
                            or not np.array_equal(direct["trace_node_index"], filtered["trace_node_index"])
                            or not np.array_equal(direct["case_counts"], filtered["case_counts"])
                            or not np.array_equal(direct["normalized_view_weights"], filtered["normalized_view_weights"])
                            or not np.array_equal(direct["fused_similarity"], filtered["fused_similarity"])):
                        raise ValueError("Candidate ablation must hold similarity, centers and membership fixed")
                    a, b = direct["original_cluster_pred"], filtered["original_cluster_pred"]
                    ha, hb = direct["hyper_labels"], filtered["hyper_labels"]
                    row.update(status="complete", same_centers=True, original_labels_identical=bool(np.array_equal(a, b)),
                        changed_original_traces=int(np.sum(a != b)), changed_hyper_instances=int(np.sum(ha != hb)),
                        original_ari=float(adjusted_rand_score(a, b)), direct_result=base.result_path,
                        candidate_result=candidate.result_path, fallback_rate=float(candidate.fallback_rate))
                for key in pipeline.evaluation.CORE_METRICS:
                    row[f"{key}_delta"] = metric_delta(candidate, base, key)
                row["clustering_seconds_delta"] = float(candidate.clustering_seconds - base.clustering_seconds)
                row["assignment_seconds_delta"] = float(candidate.assignment_seconds - base.assignment_seconds)
            output.append(row)
    return pd.DataFrame(output)


def metric_delta(candidate, reference, key):
    try:
        a, b = float(candidate[key]), float(reference[key])
        return a-b if np.isfinite(a) and np.isfinite(b) else None
    except (TypeError, ValueError):
        return None


def reference_comparisons(rows):
    """Paired descriptive deltas; no selection of the best weight on test scores."""
    output = []
    frame = pd.DataFrame(rows)
    if "weights" not in set(frame.study):
        return pd.DataFrame()
    for (dataset, seed), group in frame[frame.study == "weights"].groupby(["dataset", "seed"], sort=False):
        reference = group[np.isclose(group.weight_cf, .8) & np.isclose(group.weight_org, .1) & np.isclose(group.weight_per, .1)]
        if len(reference) > 1:
            raise ValueError("Weight sensitivity must include exactly one 0.8/0.1/0.1 reference")
        ref = reference.iloc[0] if len(reference) else None
        for _, candidate in group.iterrows():
            complete = ref is not None and ref.status == candidate.status == "complete"
            output.append({"dataset": dataset, "seed": seed, "variant": candidate.variant,
                "status": "complete" if complete else "unavailable",
                **{f"{key}_delta_from_080_010_010": metric_delta(candidate, ref, key) if complete else None
                   for key in pipeline.evaluation.CORE_METRICS}})
    return pd.DataFrame(output)


def checkpoint(rows, seeds):
    pipeline.save_tables(OUT_DIR, "experiment_raw", rows)
    summary = summarize(rows, seeds)
    pipeline.save_tables(OUT_DIR, "experiment_summary", summary)
    for study in pd.DataFrame(rows).study.unique():
        pipeline.save_tables(OUT_DIR / study, "raw", [row for row in rows if row["study"] == study])
        pipeline.save_tables(OUT_DIR / study, "summary", summary[summary.study == study])
    pipeline.save_tables(OUT_DIR / "assignment", "paired_comparisons", assignment_comparisons(rows))
    pipeline.save_tables(OUT_DIR / "weights", "reference_comparisons", reference_comparisons(rows))


@pipeline.management.managed_experiment
def run(config=None, dataset_names=None):
    config = config or ExperimentConfig()
    seeds = config.base.seeds
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(seed, bool) or not isinstance(seed, int)
                                                       or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Require distinct integer seeds in [0,2**32)")
    if not config.studies or len(set(config.studies)) != len(config.studies) or set(config.studies) - set(STUDIES):
        raise ValueError("Unknown, empty or duplicate studies")
    if not config.center_methods or len(set(config.center_methods)) != len(config.center_methods) or set(config.center_methods) - set(CENTER_METHODS):
        raise ValueError("Unknown, empty or duplicate center methods")
    if not config.candidate_ks or len(set(config.candidate_ks)) != len(config.candidate_ks) or any(
            isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in config.candidate_ks):
        raise ValueError("Candidate neighborhoods must be distinct positive integers")
    if config.base.clusters < 2 or config.base.p_max < 1 or config.base.pam_max_iter < 1 or config.base.candidate_k < 1:
        raise ValueError("Require K>=2 and positive representative and iteration budgets")
    names = set(dataset_names or [dataset["name"] for dataset in DATASETS])
    if names - {dataset["name"] for dataset in DATASETS}:
        raise ValueError("Unknown dataset")
    datasets = [dataset for dataset in DATASETS if dataset["name"] in names]
    plan = variants(config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline.snapshot_new_sources(config, datasets)
    pipeline.save_json(OUT_DIR / "config.json", {"parameters": asdict(config), "datasets": datasets,
        "reference_weights": REFERENCE_WEIGHTS, "variants": [{"study": study, "variant": name, "label": label,
            "config": asdict(variant)} for study, name, label, variant in plan],
        "weight_order": ["control_flow", "organizational", "performance"],
        "frequency_center_definition": "descending original member count; tie by saved hyper-instance row",
        "farthest_center_definition": "largest member count first, then max distance to nearest selected center",
        "candidate_ablation": "fixed PAM centers and weights; top-k intersection + all-center fallback versus all centers"})
    hyper, graph = pipeline.hyper, pipeline.graph
    hyper.SEED = 42
    hyper.REQUIRE_FULL_TRACE_COVERAGE = True
    for dataset in datasets:
        name, raw_path = dataset["name"], dataset["path"]
        pipeline.population.prepare_dataset(name, raw_path, max_cases=config.base.max_cases,
                                            population_seed=config.base.population_seed)
        hyper.run_centroid_pipeline(name, raw_path, OVER_CLUSTER_NUM=config.base.over_cluster_num,
            K=config.base.p_max, MIN_LD=config.base.min_ld, MAX_LD=config.base.max_ld)
    graph.initialize_global_vocabs([dataset["name"] for dataset in datasets], rebuild=True)
    shutil.copy2(graph._vocab_path(graph._vocab_names([dataset["name"] for dataset in datasets])), OUT_DIR / "vocabulary.json")
    rows = []
    previous_dir = pipeline.OUT_DIR
    try:
        pipeline.OUT_DIR = OUT_DIR / "shared"
        for dataset in datasets:
            name = dataset["name"]
            prepared = pipeline.prepare_similarities(name)
            for study, variant, label, settings in plan:
                print(f"{name} | {study} | {label}", flush=True)
                for seed in seeds:
                    row = pipeline.run_seed(name, seed, settings, dataset["path"], prepared["similarity_path"],
                        result_dir=OUT_DIR / name / study / variant / f"seed_{seed}",
                        experiment_context={"study": study, "variant": variant, "variant_label": label})
                    rows.append(row)
                    checkpoint(rows, seeds)
    finally:
        pipeline.OUT_DIR = previous_dir
    summary = summarize(rows, seeds)
    visible = ["dataset", "study", "variant_label", "finished_seeds", "expected_seeds"] + [f"{key}_{stat}"
        for key in pipeline.evaluation.CORE_METRICS for stat in ("mean", "std")]
    print(summary[visible].to_string(index=False), flush=True)
    return pd.DataFrame(rows), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=list(STUDIES))
    parser.add_argument("--datasets", nargs="+", choices=[dataset["name"] for dataset in DATASETS])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(pipeline.SEEDS))
    parser.add_argument("--weight", action="append", nargs=3, type=float, metavar=("CF", "ORG", "PER"))
    parser.add_argument("--simplex-step", type=float)
    parser.add_argument("--center-methods", nargs="+", choices=CENTER_METHODS, default=list(CENTER_METHODS))
    parser.add_argument("--candidate-ks", nargs="+", type=int, default=[5])
    parser.add_argument("--candidate-k", type=int, default=5)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--p-max", type=int, default=5)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--population-seed", type=int, default=42)
    parser.add_argument("--over-cluster-num", type=int)
    parser.add_argument("--pam-max-iter", type=int, default=100)
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()
    base = pipeline.Config(seeds=tuple(args.seeds), clusters=args.clusters, p_max=args.p_max,
        view_weights=REFERENCE_WEIGHTS, candidate_k=args.candidate_k, max_cases=args.max_cases,
        population_seed=args.population_seed, over_cluster_num=args.over_cluster_num, pam_max_iter=args.pam_max_iter,
        deduplicate=not args.no_dedup)
    run(ExperimentConfig(base=base, studies=tuple(args.studies),
        weight_grid=tuple(tuple(weights) for weights in args.weight) if args.weight else None,
        simplex_step=args.simplex_step, center_methods=tuple(args.center_methods), candidate_ks=tuple(args.candidate_ks)), args.datasets)


if __name__ == "__main__":
    if "--exploratory" in sys.argv:
        sys.argv.remove("--exploratory")
        main()
    else:
        from ablation import main as formal_main
        formal_main()
