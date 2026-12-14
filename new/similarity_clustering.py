"""Multi-view similarity fusion and intact-hyper-instance medoid assignment."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
import numpy as np
from baselines.sequence_kmedoids import weighted_pam

CENTER_METHODS = ("pam", "frequency", "farthest", "random")
ASSIGNMENT_MODES = ("neighbors", "all", "neighbors_no_fallback", "centers_topk")


def fuse_similarities(views, weights=(1., 1., 1.)):
    if len(views) != 3:
        raise ValueError("Exactly three similarity views are required")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Require three finite nonnegative weights with positive sum")
    matrices = [np.asarray(view, dtype=float) for view in views]
    shape = matrices[0].shape
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0:
        raise ValueError("Similarities must be nonempty square matrices")
    for matrix in matrices:
        if (matrix.shape != shape or not np.isfinite(matrix).all()
                or (matrix < 0).any() or (matrix > 1).any()
                or not np.allclose(matrix, matrix.T, atol=1e-7)
                or not np.allclose(np.diag(matrix), 1)):
            raise ValueError("Each view must be aligned, symmetric, finite, in [0,1], with diagonal 1")
    weights = weights / weights.sum()
    fused = sum(weight * matrix for weight, matrix in zip(weights, matrices))
    np.fill_diagonal(fused, 1.)
    return fused, weights


def nearest_candidates(similarity, k):
    n = len(similarity)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Candidate neighborhood must be a positive integer")
    width = min(k, max(n - 1, 0))
    result = np.empty((n, width), dtype=np.int64)
    for i in range(n):
        order = np.lexsort((np.arange(n), -similarity[i]))
        result[i] = [j for j in order if j != i][:width]
    return result


def cluster_hyper_instances(views, case_counts, *, k=5, weights=(1., 1., 1.),
                            candidate_k=5, seed=42, max_iter=100,
                            center_method="pam", assignment_mode="neighbors"):
    fused, normalized = fuse_similarities(views, weights)
    n = len(fused)
    counts = np.asarray(case_counts, dtype=float)
    if (isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n
            or counts.shape != (n,) or not np.isfinite(counts).all() or (counts <= 0).any()
            or not np.equal(counts, np.floor(counts)).all()):
        raise ValueError("Require K<=number of hyper-instances and positive original case counts")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("PAM iterations must be positive")
    if center_method not in CENTER_METHODS or assignment_mode not in ASSIGNMENT_MODES:
        raise ValueError("Unknown center selection or assignment policy")
    selection_started = time.perf_counter()
    if isinstance(candidate_k, bool) or not isinstance(candidate_k, (int, np.integer)) or candidate_k < 1:
        raise ValueError("Candidate count must be a positive integer")
    neighbors = (nearest_candidates(fused, candidate_k) if assignment_mode in ("neighbors", "neighbors_no_fallback")
                 else np.empty((n, 0), dtype=np.int64))
    candidate_selection_seconds = time.perf_counter() - selection_started
    distance = np.clip(1. - fused, 0., 1.)
    np.fill_diagonal(distance, 0.)
    # The objective sums over ORIGINAL members while each hyper-instance is
    # indivisible. It is not an unweighted objective over representative traces.
    selection_started = time.perf_counter()
    if center_method == "pam":
        _, medoids, history, converged = weighted_pam(distance, counts, k, seed=seed, max_iter=max_iter)
    else:
        order = np.lexsort((np.arange(n), -counts))
        if center_method == "frequency":
            medoids = order[:k]
        elif center_method == "random":
            medoids = np.random.default_rng(seed).choice(n, k, replace=False)
        else:
            chosen = [int(order[0])]
            while len(chosen) < k:
                nearest = distance[:, chosen].min(axis=1)
                nearest[chosen] = -np.inf
                ranking = np.lexsort((np.arange(n), -nearest))
                chosen.append(int(ranking[0]))
            medoids = np.asarray(chosen)
        history = [{"stage": "center_selection", "method": center_method, "centers": medoids.tolist()}]
        converged = True  # Direct selection finished; not a claim of PAM optimality.
    center_selection_seconds = time.perf_counter() - selection_started
    medoids = np.sort(medoids)  # Stable final cluster numbering by hyper-instance row.
    if assignment_mode == "centers_topk":
        selection_started = time.perf_counter()
        order = np.argsort(-fused[:, medoids], axis=1, kind="stable")[:, :min(candidate_k, k)]
        neighbors = medoids[order]
        candidate_selection_seconds += time.perf_counter() - selection_started
    labels = np.full(n, -1, dtype=np.int64)
    eligible = np.zeros((n, k), dtype=bool)
    fallback = np.zeros(n, dtype=bool)
    fallback_needed = np.zeros(n, dtype=bool)
    anchors = {int(node): cluster for cluster, node in enumerate(medoids)}
    assignment_started = time.perf_counter()
    for i in range(n):
        if i in anchors:
            eligible[i, anchors[i]] = True
            labels[i] = anchors[i]
            continue
        eligible[i] = np.isin(medoids, neighbors[i]) if assignment_mode != "all" else True
        if not eligible[i].any():
            fallback_needed[i] = True
            if assignment_mode == "neighbors_no_fallback":
                continue
            eligible[i] = True
            fallback[i] = True
        choices = np.flatnonzero(eligible[i])
        labels[i] = choices[np.argmax(fused[i, medoids[choices]])]
    if len(np.unique(labels[labels >= 0])) != k:
        raise RuntimeError("Medoid anchors must retain exactly K nonempty final clusters")
    return {"hyper_labels": labels, "medoid_indices": medoids, "candidate_indices": neighbors,
            "candidate_center_mask": eligible, "fallback_mask": fallback,
            "fallback_needed_mask": fallback_needed, "unassigned_mask": labels < 0,
            "fused_similarity": fused, "normalized_view_weights": normalized,
            "history": history, "converged": converged,
            "center_method": center_method, "assignment_mode": assignment_mode,
            "effective_candidate_centers": min(candidate_k, k) if assignment_mode == "centers_topk" else k if assignment_mode == "all" else None,
            "candidate_semantics": "final_centers" if assignment_mode in ("centers_topk", "all") else "hyper_instance_neighbors_intersect_centers",
            "candidate_selection_seconds": candidate_selection_seconds,
            "center_selection_seconds": center_selection_seconds,
            "assignment_seconds": time.perf_counter() - assignment_started,
            "assignment_similarity_lookups": int(sum(eligible[i].sum() for i in range(n) if i not in anchors)),
            "all_center_assignment_lookups": (n-k)*k,
            "candidate_ranking_similarity_lookups": n*k if assignment_mode == "centers_topk" else n*n if assignment_mode != "all" else 0,
            "objective": float(counts @ distance[np.arange(n), medoids[labels]]) if np.all(labels >= 0) else None,
            "all_offdiagonal_distances_zero": bool(np.all(distance == 0))}


def lift_labels(hyper_labels, node_ids, local_subsets, original_ids):
    nodes = [str(node) for node in node_ids]
    ids = [str(tid) for tid in original_ids]
    labels = np.asarray(hyper_labels)
    if labels.shape != (len(nodes),) or len(set(nodes)) != len(nodes) or len(set(ids)) != len(ids):
        raise ValueError("Invalid node or original trace identities")
    if set(nodes) != set(local_subsets):
        raise ValueError("Every original local subset must retain its hyper-instance")
    mapping, membership = {}, {}
    for node, label in zip(nodes, labels):
        for entry in local_subsets[node]:
            if len(entry) != 1:
                raise ValueError("Each local member entry must contain one original ID")
            tid = str(next(iter(entry)))
            if tid in mapping:
                raise ValueError(f"Overlapping local membership: {tid}")
            mapping[tid], membership[tid] = int(label), node
    if set(mapping) != set(ids):
        raise ValueError("Final labels must cover the complete valid original population")
    return mapping, membership
