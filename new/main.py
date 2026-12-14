"""Multi-centroid DMCHI variant with weighted similarity clustering, without GAT/DEC."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import sys
import time

SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "experiment"))
sys.path.insert(0, str(SOURCE_DIR))

import numpy as np
import pandas as pd
import sklearn
import Hyper_Instance as hyper
import build_graph as graph
import population
import trace_evaluation as evaluation
import run_management as management
import evaluation_compat
import run_cache
import resume_support
from similarity_clustering import cluster_hyper_instances, lift_labels, CENTER_METHODS, ASSIGNMENT_MODES

DATASETS = [{"name": f"Dataset{i}", "path": str(PROJECT_DIR / "data" / filename)} for i, filename in enumerate([
    "BPI_Challenge_2012.xes", "BPI_Challenge_2013.xes", "BPI_Challenge_2017.xes",
    "BPI_Challenge_2019.xes", "Hospital Billing.xes", "PermitLog.xes"], 1)]
OUT_DIR = Path("result/similarity_dmchi")
SEEDS = (42, 43, 44, 45, 46)


@dataclass(frozen=True)
class Config:
    seeds: tuple = SEEDS
    clusters: int = 5
    p_max: int = 5
    min_ld: float = 2
    max_ld: float = 50
    view_weights: tuple = (.8, .1, .1)
    candidate_k: int = 5
    pam_max_iter: int = 100
    max_cases: int | None = None
    population_seed: int = 42
    over_cluster_num: int | None = None
    center_method: str = "pam"
    assignment_mode: str = "centers_topk"
    deduplicate: bool = True


def save_json(path, data):
    management._json(path, data)


def save_tables(folder, stem, data):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{stem}.csv", index=False, encoding="utf-8-sig")
    frame.to_json(folder / f"{stem}.json", orient="records", force_ascii=False, indent=2)
    np.savez_compressed(folder / f"{stem}.npz", **{
        key: frame[key].to_numpy(dtype=str) if frame[key].dtype == object else frame[key].to_numpy() for key in frame})


def summarize(rows, seeds):
    output = []
    for dataset, group in pd.DataFrame(rows).groupby("dataset", sort=False):
        valid = group[group.status == "complete"]
        ready = len(valid) == len(seeds) and set(valid.seed) == set(seeds) and not valid.seed.duplicated().any()
        row = {"dataset": dataset, "finished_seeds": len(valid), "expected_seeds": len(seeds), "all_seeds_complete": ready}
        for key in evaluation.CORE_METRICS:
            values = pd.to_numeric(valid[key], errors="coerce")
            complete = ready and bool(np.isfinite(values).all())
            row[f"{key}_mean"] = float(values.mean()) if complete else None
            row[f"{key}_std"] = float(values.std(ddof=1)) if complete and len(seeds) > 1 else None
        output.append(row)
    return pd.DataFrame(output)


def snapshot_new_sources(config, datasets):
    run = management.current_run()
    if run is None:
        return
    manifest_path = run.path / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for source in SOURCE_DIR.iterdir():
        if source.is_file() and source.suffix in {".py", ".md"} and not source.name.startswith("test_"):
            target = run.path / "source/new" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest.append({"path": run.relative(target), "sha256": evaluation._hash(source)})
    save_json(manifest_path, manifest)
    run.config["config"]["new_similarity_variant"] = {"parameters": asdict(config), "datasets": datasets,
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
        "evaluation_protocol": asdict(evaluation.PROTOCOL),
        "model": "three similarities -> weighted fusion -> neighbor candidate routing + original-case-weighted PAM"}
    save_json(run.path / "config.json", run.config)


def raw_hyper_features(instances):
    return [np.asarray([sum(graph._normalize_weights([centroid[weight] for centroid in instance["centroids"]])[:, None]
                            * np.asarray([centroid[key] for centroid in instance["centroids"]]))
                        for instance in instances], dtype=float)
            for key, weight in (("cf_feat", "freq"), ("org_feat", "res_stability"), ("per_feat", "time_stability"))]


@management.record_step
def prepare_similarities(ds_name, feature_scalers=None, output_path=None):
    traces, representatives = graph.load_data(ds_name)
    instances = graph.build_hyper_instances(traces, representatives, ds_name)
    features = (graph.aggregate_features(instances) if feature_scalers is None else
                [scaler.transform(matrix) for scaler, matrix in zip(feature_scalers, raw_hyper_features(instances))])
    similarity_started = time.perf_counter()
    similarities = graph.compute_similarities(instances, *features)
    similarity_seconds = time.perf_counter() - similarity_started
    with open(f"product/clusters_variants_{ds_name}.json", encoding="utf-8") as stream:
        subsets = json.load(stream)
    with np.load(f"product/multi_view_features_{ds_name}.npz", allow_pickle=True) as stored:
        ids = stored["real_ids"].astype(str).tolist()
    nodes = [str(instance["cluster_id"]) for instance in instances]
    _, members = lift_labels(np.arange(len(nodes)), nodes, subsets, ids)
    counts = np.array([len(subsets[node]) for node in nodes], dtype=np.int64)
    node_lookup = {node: index for index, node in enumerate(nodes)}
    metadata = graph.aggregate_hyper_meta(instances, ds_name)
    ml, cl = graph.build_business_constraints(metadata, ds_name)
    path = Path(output_path) if output_path is not None else OUT_DIR / ds_name / "similarities.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    source_hashes = {name: evaluation._hash(Path("product") / f"{name}_{ds_name}.{ext}") for name, ext in
                     (("centroid_traces", "xes"), ("centroids_result", "json"), ("clusters_variants", "json"),
                      ("multi_view_features", "npz"))}
    np.savez_compressed(path, control_flow_similarity=similarities[0], organizational_similarity=similarities[1],
        performance_similarity=similarities[2], node_cluster_ids=np.asarray(nodes), trace_ids=np.asarray(ids),
        trace_node_index=np.array([node_lookup[members[tid]] for tid in ids]), case_counts=counts,
        representative_counts_json=json.dumps({node: len(representatives[node]) for node in nodes}),
        similarity_seconds=similarity_seconds,
        view_similarity_pair_evaluations=3*len(nodes)*(len(nodes)-1)//2,
        control_flow_token_distance_evaluations=sum(len(instances[i]["centroids"])*len(instances[j]["centroids"])
            for i in range(len(instances)) for j in range(i+1, len(instances))),
        vocab_sha256=graph.GLOBAL_VOCAB_HASH, source_sha256_json=json.dumps(source_hashes),
        must_link_pairs=ml, cannot_link_pairs=cl, cf_features=features[0], org_features=features[1], per_features=features[2])
    return {"similarity_path": str(path), "num_hyper_instances": len(nodes), "valid_cases": len(ids),
            "vocab_sha256": graph.GLOBAL_VOCAB_HASH}


def constraint_rates(labels, ml, cl):
    values = []
    rates = {}
    for key, pairs, same in (("ml_rate", ml, True), ("cl_rate", cl, False)):
        pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        satisfied = (labels[pairs[:, 0]] == labels[pairs[:, 1]]) == same if len(pairs) else np.array([], dtype=bool)
        rates[key] = round(float(satisfied.mean()), 4) if len(satisfied) else 0.0
        values.extend(satisfied.tolist())
    rates["csr"] = round(float(np.mean(values)), 4) if values else 0.0
    return rates


@resume_support.resume_seed
@management.record_step
def run_seed(ds_name, seed, config, raw_path, similarity_path, *, result_dir=None, experiment_context=None):
    folder = Path(result_dir) if result_dir is not None else OUT_DIR / ds_name / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    similarity_hash = evaluation._hash(Path(similarity_path))
    if management.current_run():
        management.current_run().archive_file(similarity_path, "similarity_input", ds_name)
    effective = {"dataset": (experiment_context or {}).get("dataset", ds_name), "dataset_id": ds_name, "seed": seed, "parameters": asdict(config),
        "similarity_sha256": similarity_hash, "similarity_path": str(Path(similarity_path).resolve()),
        "original_trace_protocol": asdict(evaluation.PROTOCOL),
        "candidate_fallback": "all medoids if no medoid is in top-k neighboring hyper-instances",
        "tie_policy": "stable node row; every medoid retains its own hyper-instance",
        "rules": "CSR diagnostic only; no pairwise rule optimization"}
    effective["experiment_context"] = experiment_context or {}
    effective["evaluation_backend"] = evaluation_compat.backend_info()
    if config.assignment_mode == "centers_topk":
        effective["candidate_fallback"] = "not needed: select at least one of the final centers by fused similarity"
    save_json(folder / "config.json", effective)
    row = {"dataset": ds_name, "seed": seed, "method": "Multi-centroid weighted-similarity DMCHI",
           "status": "running", "evaluation_status": "partial", "similarity_sha256": similarity_hash,
           **{key: None for key in evaluation.CORE_METRICS}}
    row.update(experiment_context or {}, center_method=config.center_method, assignment_mode=config.assignment_mode,
               candidate_k=config.candidate_k, weight_cf=config.view_weights[0],
               weight_org=config.view_weights[1], weight_per=config.view_weights[2])
    row["diagnostic_only"] = config.assignment_mode == "neighbors_no_fallback"
    row["publication_eligible"] = not row["diagnostic_only"] and bool(row.get("publication_eligible", True))
    try:
        with np.load(similarity_path, allow_pickle=False) as stored:
            views = [stored[key] for key in ("control_flow_similarity", "organizational_similarity", "performance_similarity")]
            nodes, ids, counts = stored["node_cluster_ids"].astype(str), stored["trace_ids"].astype(str), stored["case_counts"]
            node_index = stored["trace_node_index"].astype(int)
            ml, cl = stored["must_link_pairs"], stored["cannot_link_pairs"]
            vocab = stored["vocab_sha256"].item()
            for key in ("similarity_seconds", "view_similarity_pair_evaluations", "control_flow_token_distance_evaluations"):
                if key in stored.files:
                    row[key] = stored[key].item()
        cache = run_cache.root(config.deduplicate)
        row["deduplication_enabled"] = cache is not None
        feature_path = Path(f"product/multi_view_features_{ds_name}.npz")
        scope_hashes = {"raw_sha256": evaluation._hash(Path(raw_path)),
                        "feature_sha256": evaluation._hash(feature_path) if feature_path.is_file() else None}
        key = run_cache.digest({"schema": "similarity-clustering-v1", "seed": seed, "k": config.clusters,
            "weights": (np.asarray(config.view_weights)/sum(config.view_weights)).tolist(),
            "candidate_k": config.candidate_k, "center_method": config.center_method,
            "assignment_mode": config.assignment_mode, "max_iter": config.pam_max_iter, "numpy": np.__version__,
            "scope": scope_hashes, "implementation": run_cache.implementation_hash([
                SOURCE_DIR/"similarity_clustering.py", PROJECT_DIR/"experiment/baselines/sequence_kmedoids.py"])},
            list(zip(("cf", "org", "per"), views))+[("counts", counts), ("nodes", nodes), ("original_ids", ids), ("membership", node_index)])
        context = experiment_context or {}
        benchmark = context.get("group") in {"C", "E", "candidates"} or context.get("study") == "assignment"
        outcome, reuse = run_cache.clustering(cache, key, lambda: cluster_hyper_instances(
            views, counts, k=config.clusters, weights=config.view_weights, candidate_k=config.candidate_k,
            seed=seed, max_iter=config.pam_max_iter, center_method=config.center_method, assignment_mode=config.assignment_mode),
            folder, force_measure=benchmark)
        row.update(reuse)
        row["fresh_candidate_benchmark"] = benchmark
        row.update({name: None if reuse["clustering_reused"] else outcome[name]
                    for name in ("candidate_selection_seconds", "center_selection_seconds", "assignment_seconds")})
        row.update({key: outcome[key] for key in ("effective_candidate_centers", "candidate_semantics")})
        row.update(zip(("weight_cf", "weight_org", "weight_per"), outcome["normalized_view_weights"].tolist()))
        with open(f"product/clusters_variants_{ds_name}.json", encoding="utf-8") as stream:
            subsets = json.load(stream)
        mapped, members = lift_labels(outcome["hyper_labels"], nodes, subsets, ids)
        original_labels = np.array([mapped[tid] for tid in ids])
        if not np.array_equal(original_labels, outcome["hyper_labels"][node_index]):
            raise ValueError("Saved hyper-instance membership differs from original local subsets")
        unassigned = outcome["unassigned_mask"]
        diagnostic_only = config.assignment_mode == "neighbors_no_fallback"
        if unassigned.any():
            evaluated = {**{key: None for key in (*evaluation.CORE_METRICS, "ch", "db")},
                         "evaluation_status": "partial"}
            save_json(folder / "evaluation_skipped.json", {"reason": "Unassigned original traces: full-population quality metrics unavailable",
                "unassigned_hyper_instances": int(unassigned.sum()), "unassigned_original_traces": int(counts[unassigned].sum())})
            row.update(evaluation_reused=False, evaluation_seconds=None, evaluation_timing_measured=False)
        else:
            eval_key = run_cache.evaluation_key(ds_name, mapped, raw_path, feature_path,
                                                effective["evaluation_backend"], SOURCE_DIR/"evaluation_compat.py")
            evaluated, eval_reuse = run_cache.evaluate(cache, eval_key, lambda: evaluation_compat.evaluate(
                ds_name, mapped, method=row["method"], seed=seed, output_dir=folder/"evaluation", raw_path=raw_path,
                dataset_label=row["dataset"] if row["dataset"] != ds_name else None), folder/"evaluation",
                {"dataset":row["dataset"], "dataset_id":ds_name, "seed":seed, "method":row["method"]})
            row.update(eval_reuse)
        rates = constraint_rates(outcome["hyper_labels"], ml, cl) if not unassigned.any() else {key: None for key in ("csr", "ml_rate", "cl_rate")}
        row.update({key: evaluated[key] for key in (*evaluation.CORE_METRICS, "ch", "db")})
        row.update(rates, status=evaluated["evaluation_status"], evaluation_status=evaluated["evaluation_status"],
            valid_cases=len(ids), hyper_instances=len(nodes), realized_clusters=len(np.unique(original_labels[original_labels >= 0])),
            fallback_count=int(outcome["fallback_mask"].sum()),
            pam_converged=outcome["converged"] if config.center_method == "pam" else None,
            objective=outcome["objective"], vocab_sha256=vocab, result_path=str((folder / "result.npz").resolve()))
        row["fallback_rate"] = row["fallback_count"] / len(nodes)
        row.update(unassigned_hyper_instances=int(unassigned.sum()), unassigned_original_traces=int(counts[unassigned].sum()),
            fallback_needed_count=int(outcome["fallback_needed_mask"].sum()), diagnostic_only=diagnostic_only,
            publication_eligible=not diagnostic_only and bool(row.get("publication_eligible", True)), assignment_similarity_lookups=outcome["assignment_similarity_lookups"],
            all_center_assignment_lookups=outcome["all_center_assignment_lookups"],
            candidate_ranking_similarity_lookups=outcome["candidate_ranking_similarity_lookups"])
        row["candidate_reduction_ratio"] = (1 - row["assignment_similarity_lookups"] / row["all_center_assignment_lookups"]
                                            if row["all_center_assignment_lookups"] else 0.)
        if diagnostic_only:
            row["status"] = "diagnostic_unassigned" if unassigned.any() else "diagnostic_complete"
        row["average_candidate_centers"] = float(outcome["candidate_center_mask"].sum(axis=1).mean())
        if row["realized_clusters"] != config.clusters:
            raise ValueError("Final original trace partition does not realize the requested K")
        if evaluation._hash(Path(similarity_path)) != similarity_hash:
            raise ValueError("Similarity input changed during clustering")
        save_json(folder / "optimization_history.json", outcome["history"])
        effective["reuse"] = {key: value for key, value in row.items() if
            "reused" in key or "cache_key" in key or "timing_measured" in key}
        save_json(folder / "reuse.json", effective["reuse"])
        save_json(folder / "config.json", effective)
        save_json(folder / "cluster_sizes.json", {str(label): int(np.sum(original_labels == label)) for label in np.unique(original_labels)})
        np.savez_compressed(folder / "result.npz", **{key: value for key, value in outcome.items() if isinstance(value, np.ndarray)},
            node_cluster_ids=nodes, trace_ids=ids, original_cluster_pred=original_labels, trace_node_index=node_index,
            case_counts=counts, control_flow_similarity=views[0], organizational_similarity=views[1], performance_similarity=views[2],
            metrics_json=json.dumps(row), config_json=json.dumps(effective),
            **{key: np.nan if value is None else value for key, value in row.items()})
        pd.DataFrame({"trace_id": ids, "cluster_label": original_labels}).to_csv(folder / "trace_labels.csv", index=False)
        with open(f"product/centroids_result_{ds_name}.json", encoding="utf-8") as stream:
            representatives = json.load(stream)
        save_json(folder / "hyper_instance_relationships.json", {
            str(node): {"final_cluster": int(label), "representatives": representatives[str(node)],
                "original_trace_ids": [str(next(iter(item))) for item in subsets[str(node)]]}
            for node, label in zip(nodes, outcome["hyper_labels"])})
        # Keep the exact multi-centroid representation beside every final partition.
        save_json(folder / "representatives.json", representatives)
    except Exception as error:
        row.update(status="failed", evaluation_status="partial", publication_eligible=False, error=f"{type(error).__name__}: {error}")
    save_tables(folder, "metrics", [row])
    run_cache.write_report(run_cache.root(config.deduplicate))
    reused = "+".join(name for name, field in (("clustering", "clustering_reused"), ("evaluation", "evaluation_reused")) if row.get(field)) or "none"
    print(f"{row['dataset']} | seed={seed} | {evaluation.core_text(row)} | status={row['status']} | reused={reused}", flush=True)
    if row["status"] == "failed":
        print(row["error"], flush=True)
    return row


@management.managed_experiment
def run(config=None, dataset_names=None):
    config = config or Config()
    evaluation_compat.backend_info()
    if (not config.seeds or len(set(config.seeds)) != len(config.seeds) or any(
            isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in config.seeds)):
        raise ValueError("Require distinct integer seeds in [0,2**32)")
    from similarity_clustering import fuse_similarities
    fuse_similarities([np.eye(1)] * 3, config.view_weights)
    if config.clusters < 2 or config.candidate_k < 1 or config.p_max < 1 or config.pam_max_iter < 1:
        raise ValueError("Require K>=2, positive candidate-k, p-max and PAM iterations")
    if config.center_method not in CENTER_METHODS or config.assignment_mode not in ASSIGNMENT_MODES:
        raise ValueError("Unknown center selection or assignment policy")
    names = set(dataset_names or [dataset["name"] for dataset in DATASETS])
    if names - {dataset["name"] for dataset in DATASETS}:
        raise ValueError("Unknown datasets")
    datasets = [dataset for dataset in DATASETS if dataset["name"] in names]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_new_sources(config, datasets)
    save_json(OUT_DIR / "config.json", {"parameters": asdict(config), "datasets": datasets})
    hyper.SEED = 42
    hyper.REQUIRE_FULL_TRACE_COVERAGE = True
    for dataset in datasets:
        population.prepare_dataset(dataset["name"], dataset["path"], max_cases=config.max_cases,
                                   population_seed=config.population_seed)
        hyper.run_centroid_pipeline(dataset["name"], dataset["path"], OVER_CLUSTER_NUM=config.over_cluster_num,
            K=config.p_max, MIN_LD=config.min_ld, MAX_LD=config.max_ld)
    graph.initialize_global_vocabs([dataset["name"] for dataset in datasets], rebuild=True)
    shutil.copy2(graph._vocab_path(graph._vocab_names([dataset["name"] for dataset in datasets])), OUT_DIR / "vocabulary.json")
    rows = []
    for dataset in datasets:
        name = dataset["name"]
        prepared = prepare_similarities(name)
        for seed in config.seeds:
            rows.append(run_seed(name, seed, config, dataset["path"], prepared["similarity_path"]))
            save_tables(OUT_DIR, "similarity_raw", rows)
            save_tables(OUT_DIR, "similarity_summary", summarize(rows, config.seeds))
        save_tables(OUT_DIR / name, "metrics", [row for row in rows if row["dataset"] == name])
    summary = summarize(rows, config.seeds)
    visible = ["dataset", "finished_seeds", "expected_seeds"] + [f"{key}_{stat}"
        for key in evaluation.CORE_METRICS for stat in ("mean", "std")]
    print(summary[visible].to_string(index=False), flush=True)
    return pd.DataFrame(rows), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=[dataset["name"] for dataset in DATASETS])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--p-max", type=int, default=5)
    parser.add_argument("--min-ld", type=float, default=2)
    parser.add_argument("--max-ld", type=float, default=50)
    parser.add_argument("--weights", type=float, nargs=3, metavar=("CF", "ORG", "PER"), default=(.8, .1, .1))
    parser.add_argument("--candidate-k", type=int, default=5)
    parser.add_argument("--pam-max-iter", type=int, default=100)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--population-seed", type=int, default=42)
    parser.add_argument("--over-cluster-num", type=int)
    parser.add_argument("--center-method", choices=CENTER_METHODS, default="pam")
    parser.add_argument("--assignment-mode", choices=ASSIGNMENT_MODES, default="centers_topk")
    parser.add_argument("--no-dedup", action="store_true", help="Measure every request without run-local result reuse")
    args = parser.parse_args()
    run(Config(seeds=tuple(args.seeds), clusters=args.clusters, p_max=args.p_max, min_ld=args.min_ld,
        max_ld=args.max_ld, view_weights=tuple(args.weights), candidate_k=args.candidate_k,
        pam_max_iter=args.pam_max_iter, max_cases=args.max_cases, population_seed=args.population_seed,
        over_cluster_num=args.over_cluster_num, center_method=args.center_method, assignment_mode=args.assignment_mode,
        deduplicate=not args.no_dedup), args.datasets)


if __name__ == "__main__":
    main()
