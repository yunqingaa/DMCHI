"""Formal A-E ablations: verified BPI Challenge 2012, five random seeds."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as exploratory
import resume_support
from dataset_identity import verify_bpi2012, BPI2012_NAME
from view_diagnostics import write_view_diagnostics, write_run_diagnostics

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pm4py.objects.log.obj import EventLog, Trace
from pm4py.objects.log.exporter.xes import exporter

pipeline = exploratory.pipeline
resume_support.install_pipeline(pipeline)
OUT_DIR = Path("result/bpi2012_ablation")
RAW_LOG_PATH = pipeline.PROJECT_DIR / "data/BPI_Challenge_2012.xes"
GROUPS = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class AblationConfig:
    base: pipeline.Config = pipeline.Config(view_weights=(.8, .1, .1))
    groups: tuple = GROUPS


def configurations(config):
    base = replace(config.base, view_weights=(.8, .1, .1), center_method="pam", assignment_mode="neighbors", candidate_k=5)
    plan = []
    if "A" in config.groups:
        plan += [("A", "A1", "Single-centroid", "single", base), ("A", "A2", "Multi-centroid", "multi", base)]
    if "B" in config.groups:
        for tag, label, weights in (
                ("B1", "CF-only", (1., 0., 0.)), ("B2", "CF+ORG", (.8, .2, 0.)),
                ("B3", "CF+PER", (.8, 0., .2)), ("B4", "Equal fusion", (1/3, 1/3, 1/3)),
                ("B5", "Full multi-view", (.8, .1, .1))):
            plan.append(("B", tag, label, "multi", replace(base, view_weights=weights)))
    if "C" in config.groups:
        plan += [("C", "C1", "All centers", "multi", replace(base, assignment_mode="all")),
                 ("C", "C2", "Top-5", "multi", base),
                 ("C", "C3", "Top-10", "multi", replace(base, candidate_k=10))]
    if "D" in config.groups:
        for tag, method in zip(("D1", "D2", "D3", "D4"), ("pam", "frequency", "farthest", "random")):
            plan.append(("D", tag, method, "multi", replace(base, center_method=method)))
    if "E" in config.groups:
        plan += [("E", "E1", "All centers + maximum similarity", "multi", replace(base, assignment_mode="all")),
                 ("E", "E2", "Top-5 + maximum similarity + fallback", "multi", base),
                 ("E", "E3", "Top-5, no fallback (diagnostic)", "multi", replace(base, assignment_mode="neighbors_no_fallback"))]
    return plan


def export_selected(raw_path, selected, output):
    source = Path(raw_path).resolve(); stat = source.stat()
    index = pipeline.evaluation._load_log(str(source), stat.st_size, stat.st_mtime_ns)
    ids = {tid for representatives in selected.values() for tid, _ in representatives}
    if not ids or ids - set(index):
        raise ValueError("Invalid representative IDs")
    log = EventLog([Trace(list(index[tid]), attributes={**index[tid].attributes, "concept:name": tid}) for tid in sorted(ids)])
    exporter.apply(log, str(output), parameters={"show_progress_bar": False})


def stage(product):
    for path in Path(product).iterdir():
        shutil.copy2(path, Path("product") / path.name)


def prepare_inputs(base, raw_path):
    hyper, graph = pipeline.hyper, pipeline.graph
    hyper.SEED = 42
    hyper.REQUIRE_FULL_TRACE_COVERAGE = True
    feature = pipeline.population.prepare_dataset("Dataset1", raw_path, max_cases=base.max_cases, population_seed=base.population_seed)
    clusters, cluster_file = hyper.generate_fine_grained_clusters("Dataset1", base.over_cluster_num)
    id2seq, id2freq = hyper.load_trace_mapping("Dataset1")
    ids = [str(tid) for items in clusters.values() for item in items for tid in item]
    if len(ids) != len(set(ids)) or set(ids) != set(id2seq):
        raise ValueError("Fixed local partition must cover all valid original cases exactly once")
    multi = hyper.select_multi_centroids(clusters, base.p_max, base.min_ld, base.max_ld, id2seq, id2freq)
    multi = {node: multi[node] for node in sorted(clusters, key=str)}
    single = {node: values[:1] for node, values in multi.items()}
    if any(not values for values in multi.values()):
        raise ValueError("Every local subset must retain a representative")
    root = OUT_DIR / "shared"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cluster_file, root / "local_subsets.json")
    products = {}
    for name, selected in (("single", single), ("multi", multi)):
        product = root / name / "product"; product.mkdir(parents=True, exist_ok=False)
        pipeline.save_json(product / "centroids_result_Dataset1.json", selected)
        shutil.copy2(cluster_file, product / "clusters_variants_Dataset1.json")
        export_selected(raw_path, selected, product / "centroid_traces_Dataset1.xes")
        products[name] = product
    stage(products["multi"])
    graph.initialize_global_vocabs(["Dataset1"], rebuild=True)
    shutil.copy2(graph._vocab_path(graph._vocab_names(["Dataset1"])), root / "vocabulary.json")
    traces, selected = graph.load_data("Dataset1")
    instances = graph.build_hyper_instances(traces, selected, "Dataset1")
    scalers = [StandardScaler().fit(matrix) for matrix in pipeline.raw_hyper_features(instances)]
    pipeline.save_json(root / "shared_feature_scalers.json", {
        name: {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()} for name, scaler in zip(("CF", "ORG", "PER"), scalers)})
    paths = {}
    for name in ("single", "multi"):
        stage(products[name])
        prepared = pipeline.prepare_similarities("Dataset1", feature_scalers=scalers, output_path=root / name / "similarities.npz")
        paths[name] = Path(prepared["similarity_path"])
    with np.load(paths["single"]) as a, np.load(paths["multi"]) as b:
        for key in ("node_cluster_ids", "trace_ids", "trace_node_index", "case_counts"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Single/multi representation changed controlled membership: {key}")
        if a["vocab_sha256"].item() != b["vocab_sha256"].item():
            raise ValueError("Representation ablation must share feature vocabulary")
        n = len(a["node_cluster_ids"])
    if not 2 <= base.clusters <= n:
        raise ValueError("Final cluster/center count must be <= fixed hyper-instance count")
    pipeline.save_json(root / "controls.json", {"dataset": BPI2012_NAME, "local_partition_seed": 42,
        "local_subsets_sha256": pipeline.evaluation._hash(root / "local_subsets.json"),
        "feature_sha256": pipeline.evaluation._hash(feature), "fixed_hyper_instance_count": n,
        "fixed_final_center_count": base.clusters, "fixed_final_cluster_count": base.clusters,
        "single_selection": "highest authoritative feature variant frequency, same deterministic tie rule as full selection",
        "single_representatives": {key: len(value) for key, value in single.items()},
        "multi_representatives": {key: len(value) for key, value in multi.items()},
        "scaling": "fit once on multi-centroid features; same mean/scale applied to both representations"})
    return paths, products


def restore_inputs():
    root=OUT_DIR/"shared"
    paths={name:root/name/"similarities.npz" for name in ("single","multi")}
    products={name:root/name/"product" for name in paths}
    resume_support.validate_inputs(root,paths,products)
    return paths,products


def summarize(rows, seeds):
    output = []
    for variant, group in pd.DataFrame(rows).groupby("variant", sort=False):
        valid = group[group.status.isin(("complete", "diagnostic_complete"))]
        complete = len(valid) == len(seeds) and set(valid.seed) == set(seeds) and not valid.seed.duplicated().any()
        row = {key: group[key].iloc[0] for key in ("dataset", "group", "variant", "variant_label", "representation", "center_method", "assignment_mode", "weight_cf", "weight_org", "weight_per")}
        row.update(expected_seeds=len(seeds), completed_partition_seeds=int(group.status.isin(("complete", "diagnostic_complete", "diagnostic_unassigned")).sum()),
                   full_coverage_seeds=len(valid), all_seeds_complete=complete,
                   diagnostic_only=bool(group.diagnostic_only.any()), publication_eligible=bool(group.publication_eligible.all()))
        for name, field in (("clustering_reused_seeds", "clustering_reused"), ("evaluation_reused_seeds", "evaluation_reused"),
                            ("fresh_clustering_timing_seeds", "clustering_timing_measured")):
            row[name] = int(group[field].fillna(False).sum()) if field in group else 0
        for key in (*pipeline.evaluation.CORE_METRICS, "clustering_seconds", "center_selection_seconds", "candidate_selection_seconds", "assignment_seconds",
                    "fallback_count", "fallback_needed_count", "unassigned_hyper_instances", "unassigned_original_traces", "candidate_reduction_ratio",
                    "assignment_similarity_lookups", "candidate_ranking_similarity_lookups", "view_similarity_pair_evaluations", "control_flow_token_distance_evaluations"):
            data = valid if key in pipeline.evaluation.CORE_METRICS else group[group.status != "failed"]
            values = pd.to_numeric(data[key], errors="coerce") if key in data else pd.Series(dtype=float)
            ready = len(values) == len(seeds) and bool(np.isfinite(values).all()) and (complete if key in pipeline.evaluation.CORE_METRICS else True)
            row[f"{key}_mean"] = float(values.mean()) if ready else None
            row[f"{key}_std"] = float(values.std(ddof=1)) if ready and len(seeds)>1 else None
        output.append(row)
    return pd.DataFrame(output)


def paired_assignments(rows):
    output = []
    frame = pd.DataFrame(rows)
    for group, baseline in (("C", "C1"), ("E", "E1")):
        for seed, subset in frame[frame.group == group].groupby("seed"):
            refs = subset[subset.variant == baseline]
            if refs.empty or refs.iloc[0].status != "complete":
                continue
            ref = refs.iloc[0]
            for _, candidate in subset[subset.variant != baseline].iterrows():
                if candidate.status == "failed":
                    continue
                with np.load(ref.result_path) as a, np.load(candidate.result_path) as b:
                    for key in ("medoid_indices", "fused_similarity", "trace_ids", "trace_node_index"):
                        if not np.array_equal(a[key], b[key]):
                            raise ValueError(f"{group} ablation changed fixed centers/similarities/membership: {key}")
                    labels_a, labels_b = a["original_cluster_pred"], b["original_cluster_pred"]
                    record = {"dataset": BPI2012_NAME, "group": group, "seed": seed, "variant": candidate.variant,
                        "label_agreement": float(np.mean(labels_a == labels_b)), "original_labels_identical": bool(np.array_equal(labels_a, labels_b)),
                        "changed_original_traces": int(np.sum(labels_a != labels_b)), "unassigned_original_traces": int(np.sum(labels_b < 0)),
                        "unassigned_hyper_instances": int(np.sum(b["hyper_labels"] < 0)), "fallback_count": candidate.fallback_count}
                    record.update({f"{key}_delta": exploratory.metric_delta(candidate, ref, key) for key in pipeline.evaluation.CORE_METRICS})
                    output.append(record)
    return pd.DataFrame(output)


@pipeline.management.managed_experiment
def run(config=None, raw_path=None):
    config = config or AblationConfig()
    pipeline.evaluation_compat.backend_info()
    base = config.base
    if not config.groups or len(set(config.groups)) != len(config.groups) or set(config.groups)-set(GROUPS):
        raise ValueError("Unknown, empty or duplicate ablation groups")
    if not base.seeds or len(set(base.seeds)) != len(base.seeds) or any(isinstance(seed, bool) or not isinstance(seed, int) or not 0<=seed<2**32 for seed in base.seeds):
        raise ValueError("Require distinct integer seeds")
    source = Path(raw_path or RAW_LOG_PATH).resolve()
    identity = verify_bpi2012(source)
    resume_support.validate_identity(identity)
    resume_support.register_owner()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not resume_support.active():pipeline.save_json(OUT_DIR / "dataset_identity.json", identity)
    active_run = pipeline.management.current_run()
    if active_run:
        entry = active_run.manifest["datasets"].setdefault("Dataset1", {"steps": []})
        entry.update(display_name=BPI2012_NAME, raw_source_identity=identity)
        active_run.flush()
    run_scope = "formal" if len(base.seeds) == 5 and base.max_cases is None else "preexperiment"
    datasets = [{"name": BPI2012_NAME, "internal_business_rule_id": "Dataset1", "path": str(source)}]
    if not resume_support.active():pipeline.snapshot_new_sources(config, datasets)
    plan = configurations(config)
    resume_support.validate_plan([{"group":group,"variant":tag,"representation":representation,"settings":asdict(settings)}
                                  for group,tag,_,representation,settings in plan])
    if not resume_support.active():pipeline.save_json(OUT_DIR / "config.json", {"dataset_identity": identity, "run_scope": run_scope, "config": asdict(config),
        "variants": [{"group": group, "variant": tag, "label": label, "representation": representation, "settings": asdict(settings)}
                     for group, tag, label, representation, settings in plan],
        "E3": "diagnostic only; -1 unassigned labels preserved; full-population quality metrics unavailable if coverage incomplete"})
    preparation_started = time.perf_counter()
    prepared=resume_support.recover_preparation(restore_inputs,OUT_DIR/"shared")
    paths,products=prepared if prepared is not None else prepare_inputs(base,source)
    if prepared is None:
        pipeline.save_json(OUT_DIR / "shared/preparation.json", {"seconds": time.perf_counter()-preparation_started, "shared_across_seeds": True})
        write_view_diagnostics(paths["multi"], OUT_DIR / "view_diagnostics", pipeline.save_tables, pipeline.save_json)
    rows = []
    for group, tag, label, representation, settings in plan:
        stage(products[representation])
        for seed in base.seeds:
            context = {"dataset": BPI2012_NAME, "dataset_id": "Dataset1", "raw_source_sha256": identity["source_sha256"],
                "dataset_name": BPI2012_NAME,
                "group": group, "variant": tag, "variant_label": label, "representation": representation,
                "run_scope": run_scope, "publication_eligible": run_scope == "formal"}
            folder = OUT_DIR / "BPI_Challenge_2012" / group / tag / f"seed_{seed}"
            row = pipeline.run_seed("Dataset1", seed, settings, str(source), paths[representation], result_dir=folder, experiment_context=context)
            rows.append(row)
            if row["status"] != "failed" and group == "B" and not (folder/"view_diagnostics/center_rankings.npz").is_file():
                write_run_diagnostics(row["result_path"], folder / "view_diagnostics", pipeline.save_tables)
            pipeline.save_tables(OUT_DIR, "ablation_raw", rows)
            pipeline.save_tables(OUT_DIR, "ablation_summary", summarize(rows, base.seeds))
            pipeline.save_tables(OUT_DIR, "paired_assignment_comparisons", paired_assignments(rows))
            for completed_group in {entry["group"] for entry in rows}:
                group_rows = [entry for entry in rows if entry["group"] == completed_group]
                pipeline.save_tables(OUT_DIR / completed_group, "raw", group_rows)
                pipeline.save_tables(OUT_DIR / completed_group, "summary", summarize(group_rows, base.seeds))
    summary = summarize(rows, base.seeds)
    print(summary[["dataset", "variant", "variant_label", "full_coverage_seeds", "expected_seeds"] +
          [f"{key}_{stat}" for key in pipeline.evaluation.CORE_METRICS for stat in ("mean", "std")]].to_string(index=False), flush=True)
    return pd.DataFrame(rows), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--raw-log", type=Path, default=RAW_LOG_PATH, help="Must pass strict original BPI2012 content validation")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(pipeline.SEEDS))
    parser.add_argument("--max-cases", type=int, help="Debug subset only; marks run as preexperiment")
    parser.add_argument("--over-cluster-num", type=int)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--resume",nargs="?",const="latest",type=str,help="Continue a run directory, or the latest matching run; restores recorded parameters")
    args = parser.parse_args()
    if args.resume is not None:
        if any(arg.startswith("--") and arg!="--resume" for arg in sys.argv[1:]):
            parser.error("Use --resume [run_directory] alone; recorded parameters are restored automatically")
        return resume_support.resume_cli(args.resume,OUT_DIR,AblationConfig,pipeline.Config,run)
    base = pipeline.Config(seeds=tuple(args.seeds), view_weights=(.8,.1,.1), max_cases=args.max_cases,
                           over_cluster_num=args.over_cluster_num, deduplicate=not args.no_dedup)
    run(AblationConfig(base=base, groups=tuple(args.groups)), args.raw_log)


if __name__ == "__main__":
    main()
