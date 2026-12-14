"""Weighted PAM on exact token Levenshtein distances, without subsampling cases.

Identical sequences have identical distances to every possible medoid. Aggregating
their multiplicities therefore preserves the expanded original-case objective.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import Levenshtein
import numpy as np


class DistanceBudgetExceeded(RuntimeError):
    pass


def condense_sequences(sequences):
    sequences = [tuple(sequence) if not isinstance(sequence, str) else None for sequence in sequences]
    if any(sequence is None or not sequence for sequence in sequences):
        raise ValueError("Sequence K-medoids requires nonempty activity-token sequences")
    variants = sorted(set(sequences))
    lookup = {sequence: index for index, sequence in enumerate(variants)}
    inverse = np.array([lookup[sequence] for sequence in sequences], dtype=np.int64)
    weights = np.bincount(inverse, minlength=len(variants)).astype(np.int64)
    return variants, inverse, weights


def exact_distance_matrix(variants, output_dir, *, max_bytes=2 * 1024**3):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    maximum = max(map(len, variants), default=0)
    dtype = np.dtype(np.uint16 if maximum <= np.iinfo(np.uint16).max else np.uint32)
    n = len(variants)
    required = n * n * dtype.itemsize
    if required > max_bytes:
        raise DistanceBudgetExceeded(f"Exact {n}x{n} token-distance matrix requires {required} bytes; budget={max_bytes}")
    fingerprint = hashlib.sha256(json.dumps(variants, ensure_ascii=False).encode()).hexdigest()
    path, metadata = directory / "token_distances.npy", directory / "token_distances.json"
    if path.is_file() and metadata.is_file():
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if info.get("sequence_sha256") == fingerprint and info.get("complete"):
            matrix = np.load(path, mmap_mode="r")
            if matrix.shape == (n, n) and matrix.dtype == dtype:
                return matrix
    vocabulary = {token: index for index, token in enumerate(sorted({token for sequence in variants for token in sequence}))}
    encoded = [tuple(vocabulary[token] for token in sequence) for sequence in variants]
    partial = directory / "token_distances.partial.npy"
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=(n, n))
    for i, sequence in enumerate(encoded):
        matrix[i, i] = 0
        for j in range(i + 1, n):
            distance = Levenshtein.distance(sequence, encoded[j])
            matrix[i, j] = matrix[j, i] = distance
        if (i + 1) % 500 == 0:
            print(f"Sequence K-medoids: exact distance rows {i + 1}/{n}", flush=True)
    matrix.flush()
    matrix._mmap.close()
    partial.replace(path)
    metadata.write_text(json.dumps({"sequence_sha256": fingerprint, "shape": [n, n],
        "dtype": str(dtype), "distance": "activity_token_Levenshtein", "complete": True,
        "estimated_bytes": required}, indent=2), encoding="utf-8")
    return np.load(path, mmap_mode="r")


def weighted_pam(distances, weights, k, *, seed=42, max_iter=100, tolerance=1e-9, progress=None):
    n = len(weights)
    if distances.shape != (n, n) or not 1 <= k <= n or np.any(weights <= 0):
        raise ValueError("Invalid PAM distances, weights or cluster count")
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=np.float64)
    medoids = [int(rng.choice(n, p=weights / weights.sum()))]
    while len(medoids) < k:
        nearest = np.min(distances[:, medoids], axis=1).astype(np.float64)
        probability = weights * nearest**2
        probability[medoids] = 0
        if probability.sum() <= 0:
            medoids.append(next(index for index in range(n) if index not in medoids))
        else:
            medoids.append(int(rng.choice(n, p=probability / probability.sum())))
    history = []
    converged = False
    for iteration in range(max_iter + 1):
        current = distances[:, medoids].astype(np.float64)
        assignments = current.argmin(axis=1)
        first = current[np.arange(n), assignments]
        second = np.partition(current, 1, axis=1)[:, 1] if k > 1 else np.full(n, np.inf)
        objective = float(weights @ first)
        entry = {"stage": "weighted_PAM", "iteration": iteration, "objective": objective, "medoids": list(medoids)}
        history.append(entry)
        if progress is not None:
            progress(entry)
        if iteration == max_iter:
            break
        best = None
        for candidate in range(n):
            if candidate in medoids:
                continue
            distance = distances[:, candidate].astype(np.float64)
            base = np.minimum(first, distance)
            common = float(weights @ (base - first))
            correction = np.bincount(assignments, weights=weights * (np.minimum(second, distance) - base), minlength=k)
            costs = common + correction
            position = int(costs.argmin())
            choice = (float(costs[position]), candidate, position)
            if best is None or choice < best:
                best = choice
        if best is None or best[0] >= -tolerance:
            converged = True
            break
        medoids[best[2]] = best[1]
    medoids = np.asarray(medoids, dtype=np.int64)
    labels = np.asarray(distances[:, medoids]).argmin(axis=1)
    return labels, medoids, history, converged


def fit_sequence_kmedoids(sequences, k, *, seed, output_dir, max_iter=100, distance_bytes=2 * 1024**3, progress=None):
    variants, inverse, weights = condense_sequences(sequences)
    if len(variants) < k:
        raise ValueError(f"Only {len(variants)} distinct sequences for K={k}")
    distances = exact_distance_matrix(variants, Path(output_dir).parent / "sequence_distance_cache", max_bytes=distance_bytes)
    labels, medoids, history, converged = weighted_pam(distances, weights, k, seed=seed, max_iter=max_iter, progress=progress)
    first_rows = np.array([np.flatnonzero(inverse == medoid)[0] for medoid in medoids])
    return labels[inverse], {"variant_labels": labels, "variant_weights": weights,
        "medoid_variant_indices": medoids, "medoid_original_row_indices": first_rows,
        "history": history, "converged": converged, "unique_variants": len(variants),
        "optimization": "weighted_PAM_exact_single_swaps", "objective": "sum_original_cases_min_token_edit_distance"}
