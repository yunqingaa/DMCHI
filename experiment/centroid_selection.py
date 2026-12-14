"""Six controlled representative-selection policies for DMCHI local subsets."""
from collections import Counter
from pathlib import Path

import numpy as np

from baselines.sequence_kmedoids import exact_distance_matrix, weighted_pam

STRATEGIES = {
    "single": "Single-centroid",
    "frequency": "Frequency-only",
    "kmedoids": "K-medoids",
    "lower": "Frequency + Lower-bound",
    "upper": "Frequency + Upper-bound",
    "full": "Full DMCHI",
}


def select_representatives(data, k, min_ld, max_ld, id2seq, id2freq, *,
                           strategy="full", seed=42, output_dir=None,
                           pam_max_iter=100, distance_bytes=2 * 1024**3,
                           diagnostics=None, full_selector=None):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown representative strategy: {strategy}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not 0 <= min_ld < max_ld:
        raise ValueError("Require 0 <= min_ld < max_ld")
    if full_selector is None:
        from Hyper_Instance import select_multi_centroids
        full_selector = select_multi_centroids
    if strategy == "full":
        return full_selector(data, k, min_ld, max_ld, id2seq, id2freq)

    # Unbounded full selection gives exactly the main experiment's deduplication,
    # authoritative feature frequencies, and deterministic frequency/tie ordering.
    # Distinct token sequences always have positive distance, so none are excluded.
    maximum = max((len(rows) for rows in data.values()), default=1)
    ranked = full_selector(data, max(1, maximum), 0, float("inf"), id2seq, id2freq)
    from Hyper_Instance import calculate_edit_distance
    selected = {}
    for cluster, candidates in ranked.items():
        if strategy in {"single", "frequency"}:
            selected[cluster] = candidates[:1 if strategy == "single" else k]
        elif strategy in {"lower", "upper"}:
            chosen = []
            for candidate in candidates:
                if len(chosen) >= k:
                    break
                distances = [calculate_edit_distance(id2seq[candidate[0]], id2seq[tid]) for tid, _ in chosen]
                if all(distance > min_ld if strategy == "lower" else distance < max_ld for distance in distances):
                    chosen.append(candidate)
            selected[cluster] = chosen
        elif not candidates:
            selected[cluster] = []
        else:
            ordered = sorted(candidates, key=lambda item: (tuple(id2seq[item[0]]), item[0]))
            sequences = [tuple(id2seq[tid]) for tid, _ in ordered]
            # Each unique original ID contributes once to its local variant.
            # Never sum global variant frequencies over duplicate original cases.
            local_ids = {str(tid) for item in data[cluster] for tid in item}
            counts = Counter(tuple(id2seq[tid]) for tid in local_ids if tuple(id2seq[tid]))
            weights = np.asarray([counts[sequence] for sequence in sequences], dtype=np.int64)
            budget = min(k, len(ordered))
            if budget == len(ordered):
                medoids = np.arange(len(ordered))
                history, converged = [], True
            else:
                if output_dir is None:
                    if len(ordered)**2 * 4 > distance_bytes:
                        from baselines.sequence_kmedoids import DistanceBudgetExceeded
                        raise DistanceBudgetExceeded("Local medoid distance matrix exceeds the configured budget")
                    distances = np.zeros((len(ordered), len(ordered)), dtype=np.uint32)
                    for i, seq in enumerate(sequences):
                        for j in range(i + 1, len(sequences)):
                            distances[i, j] = distances[j, i] = calculate_edit_distance(seq, sequences[j])
                else:
                    # Hash the cluster key to avoid unsafe path components.
                    import hashlib
                    key = hashlib.sha256(str(cluster).encode()).hexdigest()[:16]
                    distances = exact_distance_matrix(sequences, Path(output_dir) / key, max_bytes=distance_bytes)
                _, medoids, history, converged = weighted_pam(distances, weights, budget,
                    seed=seed, max_iter=pam_max_iter)
                del distances
            keep = {ordered[int(index)][0] for index in medoids}
            selected[cluster] = [candidate for candidate in candidates if candidate[0] in keep]
            if diagnostics is not None:
                diagnostics[str(cluster)] = {"local_variant_weights": weights.tolist(),
                    "candidate_ids": [tid for tid, _ in ordered], "history": history,
                    "converged": converged, "objective": "sum_local_original_cases_min_token_edit_distance"}
    return dict(sorted(selected.items(), key=lambda item: (-sum(freq for _, freq in item[1]), str(item[0]))))
