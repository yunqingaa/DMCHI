"""McenTraC clustering with thesis ICS-Fitness and alignment allocation."""
import json
from pathlib import Path


def load_hyper_instances(dataset_name, product_dir="product"):
    product_dir = Path(product_dir)
    with (product_dir / f"clusters_variants_{dataset_name}.json").open(encoding="utf-8") as f:
        clusters = json.load(f)
    with (product_dir / f"centroids_result_{dataset_name}.json").open(encoding="utf-8") as f:
        instances = json.load(f)
    if set(clusters) != set(instances):
        raise ValueError("Cluster and hyperinstance labels differ")
    seen = set()
    for label, cluster in clusters.items():
        case_ids = cluster["case_ids"]
        if len(set(case_ids)) != len(case_ids) or seen.intersection(case_ids):
            raise ValueError("Case IDs must belong to exactly one hyperinstance")
        seen.update(case_ids)
        variants = {v["variant_id"]: v for v in cluster["variants"]}
        members = [cid for v in variants.values() for cid in v["case_ids"]]
        if len(members) != len(case_ids) or set(members) != set(case_ids):
            raise ValueError("Variant membership does not match cluster membership")
        for v in variants.values():
            if v["frequency"] != len(v["case_ids"]):
                raise ValueError("Variant frequency must be local case count")
        if not instances[label]:
            raise ValueError("Hyperinstances must have at least one centroid")
        for centroid in instances[label]:
            source = variants[centroid["variant_id"]]
            if any(centroid[k] != source[k] for k in ("sequence", "frequency")):
                raise ValueError("Centroid differs from local variant")
    return instances, clusters


def calculate_representativeness(hyperinstance):
    return sum(v["frequency"] for v in hyperinstance)


def generate_event_log(hyper_instances):
    from pm4py.objects.log.obj import EventLog, Trace, Event
    log = EventLog()
    for variants in hyper_instances.values():
        for variant in variants:
            sequence = variant["sequence"]
            frequency = variant["frequency"]
            if not isinstance(sequence, list) or not all(isinstance(a, str) for a in sequence):
                raise ValueError("Sequence must be a list of activity tokens")
            if type(frequency) is not int or frequency <= 0:
                raise ValueError("Frequency must be a positive integer")
            for _ in range(frequency):
                log.append(Trace([Event({"concept:name": a}) for a in sequence],
                                 attributes={"concept:name": str(len(log))}))
    return log


def heuristic_discovery(event_log):
    import pm4py
    return pm4py.discover_petri_net_heuristics(event_log)


def calculate_ics_fitness(event_log, model):
    """Equations 5.3/5.4; parsed activities are fired visible transitions.

    Invisible transitions are excluded; forced visible firings count as parsed
    and are penalized through missing tokens. Scores are not clipped.
    """
    from pm4py.algo.conformance.tokenreplay import algorithm as replay
    total = sum(len(trace) for trace in event_log)
    if not event_log or not total:
        raise ValueError("ICS-Fitness requires a nonempty log with activities")
    diagnostics = replay.apply(event_log, *model, parameters={"show_progress_bar": False})
    parsed = sum(sum(t.label is not None for t in d["activated_transitions"])
                 for d in diagnostics)
    missing = sum(d["missing_tokens"] for d in diagnostics)
    extra = sum(d["remaining_tokens"] for d in diagnostics)
    missing_traces = sum(d["missing_tokens"] > 0 for d in diagnostics)
    extra_traces = sum(d["remaining_tokens"] > 0 for d in diagnostics)
    punishment = (missing / (len(event_log) - missing_traces + 1)
                  + extra / (len(event_log) - extra_traces + 1))
    return (parsed - punishment) / total


def _token_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def calculate_similarity_matrix(initial_hyperinstance, remaining_hyperinstances):
    scores = {}
    for label, variants in remaining_hyperinstances.items():
        total = 0.0
        for a in initial_hyperinstance:
            for b in variants:
                x, y = a["sequence"], b["sequence"]
                length = max(len(x), len(y))
                total += 1 - _token_distance(x, y) / length if length else 1.0
        scores[label] = total
    return scores


def find_most_similar_hyperinstance(similarity_matrix, unassigned_labels, rejected_labels=()):
    eligible = set(unassigned_labels) - set(rejected_labels)
    return min(eligible, key=lambda label: (-similarity_matrix[label], str(label))) if eligible else None


def restore_cluster_labels(final_clusters, clusters_variants):
    result, assigned = {}, set()
    for cluster_id, labels in enumerate(final_clusters):
        for label in labels:
            if label in assigned:
                raise ValueError("Hyperinstance assigned more than once")
            assigned.add(label)
            for case_id in clusters_variants[label]["case_ids"]:
                if case_id in result:
                    raise ValueError("Case assigned more than once")
                result[case_id] = cluster_id
    if assigned != set(clusters_variants):
        raise ValueError("Some hyperinstances are unassigned")
    return result


def _log(instances, labels):
    return generate_event_log({label: instances[label] for label in labels})


def initialize_temporary_cluster(hyper_instances, target_fitness):
    ordered = sorted(hyper_instances, key=lambda x: (
        -calculate_representativeness(hyper_instances[x]), str(x)))
    for label in ordered:
        log = _log(hyper_instances, [label])
        if calculate_ics_fitness(log, heuristic_discovery(log)) >= target_fitness:
            return label
    return None


def expand_temporary_cluster(hyper_instances, initial_label, target_fitness,
                             min_cluster_size=2):
    """Minimum size counts hyperinstances; rejected candidates stay unassigned."""
    current_cluster_labels = [initial_label]
    unassigned_labels = set(hyper_instances) - {initial_label}
    rejected_labels = set()
    scores = calculate_similarity_matrix(hyper_instances[initial_label],
                                        {x: hyper_instances[x] for x in unassigned_labels})
    frequency_fallback = False
    while unassigned_labels - rejected_labels:
        eligible = unassigned_labels - rejected_labels
        if frequency_fallback:
            candidate = min(eligible, key=lambda x: (
                -calculate_representativeness(hyper_instances[x]), str(x)))
        else:
            candidate = find_most_similar_hyperinstance(scores, eligible)
        log = _log(hyper_instances, current_cluster_labels + [candidate])
        accepted = calculate_ics_fitness(log, heuristic_discovery(log)) >= target_fitness
        if accepted:
            current_cluster_labels.append(candidate)
            unassigned_labels.remove(candidate)
            frequency_fallback = False
        else:
            rejected_labels.add(candidate)
            if len(current_cluster_labels) >= min_cluster_size:
                break
            frequency_fallback = True
    if len(current_cluster_labels) < min_cluster_size:
        return None
    # Validate all remaining candidates against a fixed formal model.
    model = heuristic_discovery(_log(hyper_instances, current_cluster_labels))
    for candidate in sorted(unassigned_labels):
        if calculate_ics_fitness(_log(hyper_instances, [candidate]), model) >= target_fitness:
            current_cluster_labels.append(candidate)
    return current_cluster_labels


def allocate_remaining_hyperinstances(hyper_instances, clusters, remaining_labels,
                                     allocation_strategy="best_fit"):
    if allocation_strategy not in {"merge", "best_fit"}:
        raise ValueError("allocation_strategy must be merge or best_fit")
    clusters = [list(c) for c in clusters]
    remaining_labels = sorted(remaining_labels)
    if not remaining_labels:
        return clusters
    if not clusters:
        # No valid seed/model exists: preserve coverage as an explicit residual cluster.
        return [remaining_labels]
    if allocation_strategy == "merge":
        clusters[-1].extend(remaining_labels)
        return clusters
    import pm4py
    models = [heuristic_discovery(_log(hyper_instances, labels)) for labels in clusters]
    for label in remaining_labels:
        log = _log(hyper_instances, [label])
        scores = [pm4py.fitness_alignments(log, *model)["average_trace_fitness"]
                  for model in models]
        best = max(range(len(scores)), key=lambda i: scores[i])
        clusters[best].append(label)
    return clusters


def run_mcentrac(dataset_name, target_fitness=0.9, min_cluster_size=2,
                 num_clusters=5, allocation_strategy="best_fit",
                 product_dir="product", result_dir="result", min_cluster_ratio=None):
    """Returns case labels and writes auditable hyperinstance membership.

    Coverage is all cases in retained overclusters. Cases filtered out during
    hyperinstance generation are not silently assigned here.
    """
    if not 0 <= target_fitness <= 1:
        raise ValueError("target_fitness must be in [0, 1]")
    if min_cluster_size < 1 or num_clusters < 1:
        raise ValueError("Cluster sizes and counts must be positive")
    if allocation_strategy not in {"merge", "best_fit"}:
        raise ValueError("Unknown allocation strategy")
    instances, variants = load_hyper_instances(dataset_name, product_dir)
    if min_cluster_ratio is not None:
        if not 0 < min_cluster_ratio <= 1:
            raise ValueError("min_cluster_ratio must be in (0, 1]")
        from math import ceil
        min_cluster_size = max(1, ceil(len(instances) * min_cluster_ratio))
    assigned_labels, unassigned_labels, clusters = set(), set(instances), []
    while unassigned_labels and len(clusters) < num_clusters - 1:
        available = {x: instances[x] for x in sorted(unassigned_labels)}
        seed = initialize_temporary_cluster(available, target_fitness)
        if seed is None:
            break
        cluster = expand_temporary_cluster(available, seed, target_fitness, min_cluster_size)
        if cluster is None:
            # Retry other seeds without losing any original unassigned labels.
            del available[seed]
            while available and cluster is None:
                seed = initialize_temporary_cluster(available, target_fitness)
                if seed is None:
                    break
                cluster = expand_temporary_cluster(available, seed, target_fitness, min_cluster_size)
                if cluster is None:
                    del available[seed]
            if cluster is None:
                break
        clusters.append(cluster)
        assigned_labels.update(cluster)
        unassigned_labels.difference_update(cluster)
    clusters = allocate_remaining_hyperinstances(instances, clusters, unassigned_labels,
                                                allocation_strategy)
    labels = restore_cluster_labels(clusters, variants)
    destination = Path(result_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output = {"allocation_strategy": allocation_strategy, "target_fitness": target_fitness,
              "min_cluster_size": min_cluster_size, "min_cluster_ratio": min_cluster_ratio,
              "hyperinstance_clusters": clusters,
              "case_labels": labels, "coverage": "retained_overclusters"}
    (destination / f"mcentrac_{dataset_name}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return labels
