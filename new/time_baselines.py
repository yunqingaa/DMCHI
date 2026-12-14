"""Fresh baseline end-to-end timing, excluding all quality evaluation."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment'))
import external_baselines as suite
import numpy as np
import torch


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fit_labels(method, seed, inputs, config):
    if method == 'concat':
        return suite.KMeans(config.n_clusters, random_state=seed, n_init=config.n_init).fit_predict(inputs['X'])
    if method == 'kmedoids':
        return suite.fit_sequence_kmedoids(inputs['sequences'], config.n_clusters, seed=seed,
            output_dir=Path('temporary_pam'), max_iter=config.pam_max_iter,
            distance_bytes=int(config.distance_memory_gib * 1024**3))[0]
    if method == 'dec':
        return suite.fit_dec(inputs['X'], config.n_clusters, seed=seed,
                             config=config.dec, device=config.device)[0]
    if method == 'entropic':
        return suite.fit_entropic(inputs['sequences'], config.n_clusters, seed=seed)[0]
    if method == 'mtc':
        suite.check_mtc_budget(len(inputs['ids']), [1, 1, 1], config.mtc)
        views = suite.native_mtc_profiles(inputs, Path('temporary_mtc'))
        return suite.fit_mtc(views, config.n_clusters, seed=seed,
                             config=config.mtc, device=config.device)[0]
    raise ValueError(f'Unknown baseline: {method}')


def measure(config, datasets):
    origin = Path.cwd()
    rows = []
    for dataset in datasets:
        for method in config.methods:
            for seed in config.seeds:
                print(f"{dataset['name']} | {suite.METHODS[method]} | seed={seed} | measuring...", flush=True)
                row = dict(dataset=dataset['name'], method=method, seed=seed, status='failed', seconds=None)
                # Every request has a fresh input/algorithm cache and no archive.
                with tempfile.TemporaryDirectory(prefix='baseline_timing_', dir=origin) as temporary:
                    try:
                        os.chdir(temporary)
                        with open(os.devnull, 'w', encoding='utf-8') as sink:
                            with redirect_stdout(sink), redirect_stderr(sink):
                                suite.evaluation._load_log.cache_clear()
                                synchronize()
                                started = time.perf_counter()
                                inputs = suite.load_inputs(dataset['name'], dataset['path'], config)
                                labels = np.asarray(fit_labels(method, seed, inputs, config), dtype=np.int64)
                                if labels.shape != (len(inputs['ids']),) or np.any(labels < 0):
                                    raise ValueError('Must label every valid original case')
                                mapping = dict(zip(inputs['ids'], map(int, labels)))
                                if len(mapping) != len(inputs['ids']) or len(set(mapping.values())) != config.n_clusters:
                                    raise ValueError('Must realize K nonempty clusters with unique original IDs')
                                synchronize()
                                elapsed = time.perf_counter() - started
                        row.update(status='complete', seconds=elapsed, valid_cases=len(mapping))
                    except Exception as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    finally:
                        os.chdir(origin)
                rows.append(row)
                print(f"{dataset['name']} | {suite.METHODS[method]} | seed={seed} | "
                      + (f"end_to_end_no_evaluation_seconds={row['seconds']:.6f} | cases={row['valid_cases']}"
                         if row['status'] == 'complete' else f"FAILED: {row['error']}"), flush=True)
    print('\nDataset | Baseline | completed/requested | mean_seconds | sample_std_seconds', flush=True)
    for dataset in datasets:
        for method in config.methods:
            values = [r['seconds'] for r in rows if r['dataset'] == dataset['name']
                      and r['method'] == method and r['status'] == 'complete']
            complete = len(values) == len(config.seeds)
            mean = f'{statistics.mean(values):.6f}' if complete else 'N/A (incomplete)'
            std = f'{statistics.stdev(values):.6f}' if complete and len(values) > 1 else 'N/A'
            print(f"{dataset['name']} | {suite.METHODS[method]} | {len(values)}/{len(config.seeds)} | {mean} | {std}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=[d['name'] for d in suite.DATASETS])
    parser.add_argument('--methods', nargs='+', choices=list(suite.METHODS), default=list(suite.DEFAULT_METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(suite.SEEDS))
    parser.add_argument('--clusters', type=int, default=5)
    parser.add_argument('--max-cases', type=int)
    parser.add_argument('--population-seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--n-init', type=int, default=10)
    parser.add_argument('--pam-max-iter', type=int, default=100)
    parser.add_argument('--distance-memory-gib', type=float, default=2.)
    parser.add_argument('--dec-pretrain-epochs', type=int, default=50)
    parser.add_argument('--dec-epochs', type=int, default=100)
    parser.add_argument('--mtc-pretrain-epochs', type=int, default=2000)
    parser.add_argument('--mtc-epochs', type=int, default=400)
    parser.add_argument('--mtc-memory-gib', type=float, default=16.)
    parser.add_argument('--mtc-spectral-mode', choices=['source_detached', 'soft_adjacency'], default='source_detached')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error('Seeds must be distinct integers in [0, 2**32)')
    if len(set(args.methods)) != len(args.methods):
        parser.error('Methods must be distinct')
    if args.clusters < 2 or min(args.n_init, args.pam_max_iter, args.dec_pretrain_epochs,
                               args.dec_epochs, args.mtc_pretrain_epochs, args.mtc_epochs) < 1:
        parser.error('Require K>=2 and positive iteration counts')
    if not np.isfinite([args.distance_memory_gib, args.mtc_memory_gib]).all() or min(args.distance_memory_gib, args.mtc_memory_gib) <= 0:
        parser.error('Memory budgets must be finite and positive')
    config = suite.BaselineConfig(n_clusters=args.clusters, seeds=tuple(args.seeds), methods=tuple(args.methods),
        max_cases=args.max_cases, population_seed=args.population_seed, device=args.device, n_init=args.n_init,
        pam_max_iter=args.pam_max_iter, distance_memory_gib=args.distance_memory_gib,
        dec=replace(suite.DECConfig(), pretrain_epochs=args.dec_pretrain_epochs, epochs=args.dec_epochs),
        mtc=replace(suite.MTCConfig(), pretrain_epochs=args.mtc_pretrain_epochs, epochs=args.mtc_epochs,
                    memory_gib=args.mtc_memory_gib, spectral_mode=args.mtc_spectral_mode))
    datasets = [dict(d, path=str((Path(suite.__file__).resolve().parent / d['path']).resolve()))
                for d in suite.DATASETS if args.datasets is None or d['name'] in args.datasets]
    for dataset in datasets:
        if not Path(dataset['path']).is_file():
            parser.error(f"Missing raw log: {dataset['path']}")
        print(f"{dataset['name']} = {dataset['path']}", flush=True)
    print('Fresh preprocessing for each method/seed. No quality evaluation or persistent result files. '
          'Temporary intermediates are removed; import/GPU initialization and temporary cleanup are outside timing.', flush=True)
    if config.max_cases is not None:
        print(f'DEBUG SUBSET: max_cases={config.max_cases}', flush=True)
    measure(config, datasets)


if __name__ == '__main__':
    main()
