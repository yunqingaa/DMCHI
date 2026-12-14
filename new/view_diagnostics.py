"""View distributions, view correlations, neighborhoods and center rankings."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau

VIEW_KEYS = ("control_flow_similarity", "organizational_similarity", "performance_similarity")
VIEW_NAMES = ("CF", "ORG", "PER")


def safe_correlation(a, b, rank=False):
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    value = spearmanr(a, b).statistic if rank else np.corrcoef(a, b)[0, 1]
    return float(value) if np.isfinite(value) else None


def write_view_diagnostics(similarity_path, output_dir, save_tables, save_json, neighbor_k=5):
    from similarity_clustering import nearest_candidates
    with np.load(similarity_path) as stored:
        views = [stored[key] for key in VIEW_KEYS]
    n = len(views[0]); indices = np.triu_indices(n, 1)
    values = [matrix[indices] for matrix in views]
    distributions, correlations = [], []
    histograms = {}
    for name, scores in zip(VIEW_NAMES, values):
        record = {"view": name, "off_diagonal_pairs": len(scores)}
        record.update({key: float(value) for key, value in zip(
            ("minimum", "q05", "q25", "median", "q75", "q95", "maximum"), np.quantile(scores, [0, .05, .25, .5, .75, .95, 1]))})
        record.update(mean=float(scores.mean()), std=float(scores.std()),
                      zero_fraction=float(np.mean(scores == 0)), one_fraction=float(np.mean(scores == 1)))
        distributions.append(record)
        histograms[f"{name}_counts"], histograms[f"{name}_edges"] = np.histogram(scores, bins=20, range=(0, 1))
    for i, j in combinations(range(3), 2):
        correlations.append({"view_a": VIEW_NAMES[i], "view_b": VIEW_NAMES[j],
            "pearson": safe_correlation(values[i], values[j]), "spearman": safe_correlation(values[i], values[j], rank=True)})
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    save_tables(folder, "distributions", distributions)
    save_tables(folder, "view_correlations", correlations)
    np.savez_compressed(folder / "view_distributions.npz", **dict(zip(VIEW_NAMES, values)), **histograms)
    np.savez_compressed(folder / "view_neighbors.npz", **{
        name: nearest_candidates(matrix, neighbor_k) for name, matrix in zip(VIEW_NAMES, views)})
    save_json(folder / "definitions.json", {"distribution": "unique off-diagonal hyper-instance pairs; excludes self similarities",
        "constant_correlation": "null (undefined), never zero-imputed", "neighbor_k": neighbor_k})


def write_run_diagnostics(result_path, output_dir, save_tables, neighbor_k=5):
    from similarity_clustering import nearest_candidates
    with np.load(result_path) as stored:
        views = [stored[key] for key in VIEW_KEYS]
        fused = stored["fused_similarity"]
        centers = stored["medoid_indices"]
        center_ids = stored["node_cluster_ids"][centers]
    fused_neighbors = nearest_candidates(fused, neighbor_k)
    neighbors = [nearest_candidates(matrix, neighbor_k) for matrix in views]
    changes, rankings = [], []
    fused_scores = fused[:, centers]
    fused_order = np.argsort(-fused_scores, axis=1, kind="stable")
    all_ranks = {"fused": fused_order}
    all_scores = {"fused_scores": fused_scores}
    for name, matrix, near in zip(VIEW_NAMES, views, neighbors):
        scores = matrix[:, centers]
        order = np.argsort(-scores, axis=1, kind="stable")
        all_ranks[name] = order
        all_scores[f"{name}_scores"] = scores
        for i in range(len(fused)):
            a, b = set(map(int, near[i])), set(map(int, fused_neighbors[i]))
            changes.append({"view": name, "hyper_row": i,
                "neighbor_jaccard_with_fusion": len(a & b)/len(a | b) if a | b else 1.,
                "changed_neighbor_count": len(a ^ b), "neighbors_identical": a == b})
            tau = kendalltau(scores[i], fused_scores[i]).statistic if len(centers) > 1 else None
            rankings.append({"view": name, "hyper_row": i, "top_center_matches_fusion": bool(order[i, 0] == fused_order[i, 0]),
                "center_rank_kendall_tau": float(tau) if tau is not None and np.isfinite(tau) else None,
                "distinct_center_scores": int(len(np.unique(scores[i]))),
                "scores_spearman": safe_correlation(scores[i], fused_scores[i], rank=True)})
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    save_tables(folder, "neighbor_changes", changes)
    save_tables(folder, "center_ranking_changes", rankings)
    np.savez_compressed(folder / "center_rankings.npz", centers=centers, center_hyper_ids=center_ids, **all_ranks, **all_scores)
