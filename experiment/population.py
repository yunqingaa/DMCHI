"""One deterministic original-case population for DMCHI and external baselines."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import getdata
import trace_evaluation as evaluation


sys.modules.setdefault("_ci_population", sys.modules[__name__])


def prepare_dataset(dataset_name, raw_path, *, max_cases=None, population_seed=42):
    if max_cases is not None and (isinstance(max_cases, bool) or max_cases < 2):
        raise ValueError("max_cases must be at least 2, or None for all valid cases")
    source = Path(raw_path).resolve()
    source_hash = evaluation._hash(source)
    feature_path = Path("product") / f"multi_view_features_{dataset_name}.npz"
    scope = "all_valid" if max_cases is None else "fixed_uniform_subset"
    if getdata.feature_cache_is_current(feature_path):
        with np.load(feature_path, allow_pickle=True) as stored:
            if ("population_config_json" in stored.files
                    and json.loads(stored["population_config_json"].item()).get("source_sha256") == source_hash
                    and json.loads(stored["population_config_json"].item()).get("max_cases") == max_cases
                    and json.loads(stored["population_config_json"].item()).get("population_seed") == population_seed):
                return feature_path
    if max_cases is None:
        getdata.readfile(dataset_name, str(source))
    else:
        stat = source.stat()
        index = evaluation._load_log(str(source), stat.st_size, stat.st_mtime_ns)
        eligible = sorted(tid for tid, trace in index.items()
                          if any("concept:name" in event for event in trace)
                          and sum(event.get("time:timestamp") is not None for event in trace) > 1)
        if len(eligible) > max_cases:
            eligible = sorted(np.random.default_rng(population_seed).choice(eligible, max_cases, replace=False).tolist())
        if len(eligible) < 2:
            raise ValueError("Not enough valid original cases")
        from pm4py.objects.log.obj import EventLog
        log = EventLog([index[tid] for tid in eligible])
        getdata.get_feature(dataset_name, log, eligible, source.stem, raw_log_path=str(source))
    with np.load(feature_path, allow_pickle=True) as stored:
        arrays = {key: stored[key] for key in stored.files}
    ids = arrays["real_ids"].astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("Case population requires unique original IDs")
    population = {"scope": scope, "max_cases": max_cases, "population_seed": int(population_seed),
                  "source_sha256": source_hash, "valid_cases": len(ids),
                  "trace_ids_sha256": hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()}
    arrays["population_config_json"] = json.dumps(population, sort_keys=True)
    with feature_path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    feature_path.with_suffix(".tmp").replace(feature_path)
    feature_path.with_name(f"population_{dataset_name}.json").write_text(
        json.dumps({**population, "trace_ids": ids}, ensure_ascii=False, indent=2), encoding="utf-8")
    return feature_path
