"""Measure fresh DMCHI execution through original-case labels, without evaluation."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_timed_similarity_pipeline', ROOT / 'main.py')
pipeline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipeline
spec.loader.exec_module(pipeline)
from similarity_clustering import cluster_hyper_instances, lift_labels, fuse_similarities


def original_labels(name, config, seed):
    """Use the main experiment's view definitions and intact local memberships."""
    graph = pipeline.graph
    traces, representatives = graph.load_data(name)
    instances = graph.build_hyper_instances(traces, representatives, name)
    views = graph.compute_similarities(instances, *graph.aggregate_features(instances))
    with open(f'product/clusters_variants_{name}.json', encoding='utf-8') as stream:
        subsets = json.load(stream)
    with np.load(f'product/multi_view_features_{name}.npz', allow_pickle=True) as data:
        ids = data['real_ids'].astype(str).tolist()
    nodes = [str(instance['cluster_id']) for instance in instances]
    counts = np.asarray([len(subsets[node]) for node in nodes], dtype=np.int64)
    outcome = cluster_hyper_instances(views, counts, k=config.clusters, weights=config.view_weights,
        candidate_k=config.candidate_k, seed=seed, max_iter=config.pam_max_iter,
        center_method=config.center_method, assignment_mode=config.assignment_mode)
    mapping, _ = lift_labels(outcome['hyper_labels'], nodes, subsets, ids)
    if any(label < 0 for label in mapping.values()) or len(set(mapping.values())) != config.clusters:
        raise ValueError('Final original-case labels must cover all valid cases with exactly K clusters')
    return {'valid_cases': len(ids), 'hyper_instances': len(nodes), 'clusters': len(set(mapping.values()))}


def measure(config, datasets):
    """Every seed repeats preprocessing in an empty, automatically removed workspace."""
    origin = Path.cwd()
    measurements = []
    for seed in config.seeds:
        print(f'seed={seed} | reading data through final original-case labels...', flush=True)
        # Only existing preprocessing interfaces require disk intermediates. They
        # stay in a private temporary directory, never in experiment_runs/product.
        with tempfile.TemporaryDirectory(prefix='dmchi_timing_', dir=origin) as temporary:
            try:
                os.chdir(temporary)
                with open(os.devnull, 'w', encoding='utf-8') as sink:
                    with redirect_stdout(sink), redirect_stderr(sink):
                        pipeline.evaluation._load_log.cache_clear()
                        pipeline.hyper.SEED = 42
                        pipeline.hyper.REQUIRE_FULL_TRACE_COVERAGE = True
                        started = time.perf_counter()
                        for dataset in datasets:
                            pipeline.population.prepare_dataset(dataset['name'], dataset['path'],
                                max_cases=config.max_cases, population_seed=config.population_seed)
                            pipeline.hyper.run_centroid_pipeline(dataset['name'], dataset['path'],
                                OVER_CLUSTER_NUM=config.over_cluster_num, K=config.p_max,
                                MIN_LD=config.min_ld, MAX_LD=config.max_ld)
                        pipeline.graph.initialize_global_vocabs([d['name'] for d in datasets], rebuild=True)
                        populations = {d['name']: original_labels(d['name'], config, seed) for d in datasets}
                        seconds = time.perf_counter() - started
            finally:
                os.chdir(origin)
        measurements.append(seconds)
        print(f'seed={seed} | end_to_end_no_evaluation_seconds={seconds:.6f}', flush=True)
        for name, counts in populations.items():
            print(f"  {name}: cases={counts['valid_cases']}, hyper_instances={counts['hyper_instances']}, "
                  f"clusters={counts['clusters']}", flush=True)
    print(f'end_to_end_no_evaluation_seconds: mean={statistics.mean(measurements):.6f}, '
          f'sample_std={statistics.stdev(measurements):.6f}' if len(measurements) > 1 else
          f'end_to_end_no_evaluation_seconds: mean={measurements[0]:.6f}, sample_std=N/A', flush=True)
    return measurements


def main():
    defaults = pipeline.Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=[d['name'] for d in pipeline.DATASETS])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(defaults.seeds))
    parser.add_argument('--clusters', type=int, default=defaults.clusters)
    parser.add_argument('--p-max', type=int, default=defaults.p_max)
    parser.add_argument('--min-ld', type=float, default=defaults.min_ld)
    parser.add_argument('--max-ld', type=float, default=defaults.max_ld)
    parser.add_argument('--weights', nargs=3, type=float, default=defaults.view_weights)
    parser.add_argument('--candidate-k', type=int, default=defaults.candidate_k)
    parser.add_argument('--pam-max-iter', type=int, default=defaults.pam_max_iter)
    parser.add_argument('--max-cases', type=int)
    parser.add_argument('--population-seed', type=int, default=defaults.population_seed)
    parser.add_argument('--over-cluster-num', type=int)
    parser.add_argument('--center-method', choices=pipeline.CENTER_METHODS, default=defaults.center_method)
    parser.add_argument('--assignment-mode', choices=['centers_topk', 'neighbors', 'all'], default=defaults.assignment_mode)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error('Seeds must be distinct integers in [0, 2**32)')
    if min(args.clusters, args.p_max, args.candidate_k, args.pam_max_iter) < 1 or args.clusters < 2:
        parser.error('Require K>=2 and positive representative/candidate/iteration counts')
    if not np.isfinite([args.min_ld, args.max_ld]).all() or not 0 <= args.min_ld < args.max_ld:
        parser.error('Require finite 0 <= min-ld < max-ld')
    fuse_similarities([np.eye(1)] * 3, args.weights)
    config = pipeline.Config(seeds=tuple(args.seeds), clusters=args.clusters, p_max=args.p_max,
        min_ld=args.min_ld, max_ld=args.max_ld, view_weights=tuple(args.weights), candidate_k=args.candidate_k,
        pam_max_iter=args.pam_max_iter, max_cases=args.max_cases, population_seed=args.population_seed,
        over_cluster_num=args.over_cluster_num, center_method=args.center_method, assignment_mode=args.assignment_mode,
        deduplicate=False)
    datasets = [dict(d, path=str(Path(d['path']).resolve())) for d in pipeline.DATASETS
                if args.datasets is None or d['name'] in args.datasets]
    for dataset in datasets:
        if not Path(dataset['path']).is_file():
            parser.error(f"Missing raw log: {dataset['path']}")
    print('Vocabulary scope: ' + ', '.join(d['name'] for d in datasets), flush=True)
    print('Each seed rebuilds all selected data; reported duration is for the entire selected batch. '
          'No quality evaluation or persistent result files. Temporary intermediates are removed.', flush=True)
    if config.max_cases is not None:
        print(f'DEBUG SUBSET: max_cases={config.max_cases}', flush=True)
    measure(config, datasets)


if __name__ == '__main__':
    main()
