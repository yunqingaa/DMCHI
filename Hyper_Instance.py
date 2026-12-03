import numpy as np
import json
from Levenshtein import distance
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances
from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.objects.log.obj import EventLog
import os

os.makedirs("product", exist_ok=True)
from collections import Counter

def generate_fine_grained_clusters(dataset_name,OVER_CLUSTER_NUM=None, MIN_SAMPLES=3, MAX_AVG_DISTANCE=1.5):
    os.makedirs("result", exist_ok=True)
    FEATURE_PATH = f"product/multi_view_features_{dataset_name}.npz"
    data = np.load(FEATURE_PATH, allow_pickle=True)

    F = data['reduced']

    num_traces = F.shape[0]

    if OVER_CLUSTER_NUM is None:
        OVER_CLUSTER_NUM = get_adaptive_overcluster_num(num_traces)

    print(f"✅ Feature loading complete | Total number of trajectories: {num_traces}")
    print(f"📌 Adaptive Ko = {OVER_CLUSTER_NUM}")

    real_trace_ids = [str(tid) for tid in data['real_ids']]
    if 'activity_sequences_json' not in data:
        raise ValueError("Regenerate features with getdata.py: activity_sequences_json is required")
    activity_sequences = [json.loads(value) for value in data['activity_sequences_json']]
    if len(activity_sequences) != num_traces or len(real_trace_ids) != num_traces:
        raise ValueError("Feature rows, sequences and real_ids must be aligned")

    print(f"✅ Feature loading complete | Total number of trajectories: {F.shape[0]}")
    kmeans = KMeans(n_clusters=OVER_CLUSTER_NUM, random_state=42, n_init="auto")
    cluster_labels = kmeans.fit_predict(F)
    centroids = kmeans.cluster_centers_

    clusters_variants = {}
    new_cluster_id = 0
    for cluster_id in range(OVER_CLUSTER_NUM):
        sample_indices = np.where(cluster_labels == cluster_id)[0]
        sample_size = len(sample_indices)
        if sample_size < MIN_SAMPLES:
            continue
        cluster_features = F[sample_indices]
        distances = pairwise_distances(cluster_features, [centroids[cluster_id]]).flatten()
        avg_dist = np.mean(distances)
        if avg_dist > MAX_AVG_DISTANCE:
            continue

        variant_groups = {}
        for idx in sample_indices:
            sequence = tuple(activity_sequences[idx])
            variant_groups.setdefault(sequence, []).append(real_trace_ids[idx])
        variants = [
            {"variant_id": f"v{i:03d}", "sequence": list(sequence),
             "frequency": len(case_ids), "case_ids": case_ids,
             "representative_trace_id": case_ids[0]}
            for i, (sequence, case_ids) in enumerate(variant_groups.items(), 1)
        ]
        clusters_variants[str(new_cluster_id)] = {
            "variants": variants,
            "case_ids": [real_trace_ids[idx] for idx in sample_indices],
        }
        new_cluster_id += 1
    CLUSTER_TEMP_PATH = f"product/clusters_variants_{dataset_name}.json"
    with open(CLUSTER_TEMP_PATH, 'w', encoding='utf-8') as f:
        json.dump(clusters_variants, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    print(f"🎯 【{dataset_name}】Clustering complete | Number of valid subclusters: {len(clusters_variants)}")
    print("=" * 60)
    return clusters_variants, CLUSTER_TEMP_PATH

def load_trace_mapping(dataset_name, include_sequences=False):
    FEATURE_PATH = f"product/multi_view_features_{dataset_name}.npz"
    data = np.load(FEATURE_PATH, allow_pickle=True)
    real_ids = [str(tid) for tid in data['real_ids'].tolist()]
    activities = data['activities'].tolist()
    frequencies = [int(f) for f in data['frequencies'].tolist()]
    id2seq = {tid: seq for tid, seq in zip(real_ids, activities)}
    id2freq = {tid: freq for tid, freq in zip(real_ids, frequencies)}
    if include_sequences:
        if 'activity_sequences_json' not in data:
            raise ValueError("Regenerate features with getdata.py: activity_sequences_json is required")
        sequences = [json.loads(value) for value in data['activity_sequences_json']]
        return id2seq, id2freq, dict(zip(real_ids, sequences))
    return id2seq, id2freq

def calculate_edit_distance(seq1, seq2):
    return distance(seq1, seq2)

def sort_centroids_by_frequency(centro_by_cluster):
    centroid_sums = {label: sum(freq for _, freq in centroids) for label, centroids in centro_by_cluster.items()}
    sorted_labels = sorted(centroid_sums.items(), key=lambda x: x[1], reverse=True)
    sorted_result = {label: sorted(centro_by_cluster[label], key=lambda x: x[1], reverse=True) for label, _ in
                     sorted_labels}
    return sorted_result

def select_multi_centroids(data, k, min_ld, max_ld, id2seq, id2freq):
    """
    Paper-aligned multi-centroid selection.

    Eq. (8): choose the first centroid by frequency dominance.
    Eq. (11): add a new centroid only when, for every selected centroid h,
    min_ld < Lev(candidate, h) < max_ld.
    """
    centroids = {}

    for cluster_id, traces_list in data.items():
        all_traces = [(list(t.keys())[0], list(t.values())[0]) for t in traces_list]

        # Keep one representative id for each unique activity sequence.
        # If duplicate sequences exist, retain the one with the largest frequency.
        unique_seq = {}
        for tid, freq in all_traces:
            seq = id2seq[tid]
            if seq not in unique_seq or freq > unique_seq[seq][1]:
                unique_seq[seq] = (tid, freq)

        candidates = list(unique_seq.values())
        if not candidates:
            centroids[cluster_id] = []
            continue

        # Frequency dominance, with centrality as the tie breaker.
        def avg_edit_to_others(item):
            tid, _ = item
            if len(candidates) <= 1:
                return 0.0
            seq = id2seq[tid]
            dists = [calculate_edit_distance(seq, id2seq[other_tid])
                     for other_tid, _ in candidates if other_tid != tid]
            return float(np.mean(dists)) if dists else 0.0

        candidates.sort(key=lambda x: (-x[1], avg_edit_to_others(x)))

        selected = [candidates[0]]

        # Structural diversity according to Eq. (11).
        for cand in candidates[1:]:
            if len(selected) >= k:
                break

            cand_seq = id2seq[cand[0]]
            valid = True
            for sel in selected:
                sel_seq = id2seq[sel[0]]
                dist = calculate_edit_distance(cand_seq, sel_seq)
                if not (min_ld < dist < max_ld):
                    valid = False
                    break

            if valid:
                selected.append(cand)

        centroids[cluster_id] = selected[:k]

    return sort_centroids_by_frequency(centroids)

def filter_and_save_log(centroid_data, dataset_name, raw_log_path):
    centroid_ids = set()
    for cluster in centroid_data.values():
        for tid, _ in cluster:
            centroid_ids.add(str(tid).strip())
    print(f"\n✅ 【{dataset_name}】Total number of centroid trajectories to be screened：{len(centroid_ids)}")
    if len(centroid_ids) == 0:
        print("No centroid ID found, exiting export")
        return None

    EXPORT_XES_PATH = f"product/centroid_traces_{dataset_name}.xes"
    log = xes_importer.apply(raw_log_path)
    filtered_traces = [trace for trace in log if str(trace.attributes.get("case:concept:name",
                                                                          trace.attributes.get("concept:name",
                                                                                               ""))).strip() in centroid_ids]
    filtered_log = EventLog(filtered_traces)
    xes_exporter.apply(filtered_log, EXPORT_XES_PATH)
    print(f"✅ 【{dataset_name}】Number of tracks successfully exported：{len(filtered_log)}")
    print(f"The centre of mass trajectory has been saved：{EXPORT_XES_PATH}")
    return EXPORT_XES_PATH

def get_adaptive_overcluster_num(num_traces=None):
    if num_traces < 5000:
        return 20
    elif num_traces < 20000:
        return 50
    else:
        return 100

def run_centroid_pipeline(
        dataset_name,
        RAW_XES_PATH,
        OVER_CLUSTER_NUM=None,
        MIN_SAMPLES=3,
        MAX_AVG_DISTANCE=1.5,
        K=5,
        MIN_LD=2,
        MAX_LD=50
):
    # if OVER_CLUSTER_NUM is None:
    #     OVER_CLUSTER_NUM = get_adaptive_overcluster_num(dataset_name=dataset_name)

    print("\n" + "=" * 80)
    print(f"🚀 【{dataset_name}】Operating parameters：Ko={OVER_CLUSTER_NUM}, p={K}, min_ld={MIN_LD}, max_ld={MAX_LD}")
    print("=" * 80)

    cluster_result, _ = generate_fine_grained_clusters(dataset_name, OVER_CLUSTER_NUM, MIN_SAMPLES, MAX_AVG_DISTANCE)
    id2seq, id2freq, id2activities = load_trace_mapping(dataset_name, include_sequences=True)
    # Adapt local variants to the existing selection interface and distance semantics.
    selection_data = {
        label: [{v["representative_trace_id"]: v["frequency"]} for v in cluster["variants"]]
        for label, cluster in cluster_result.items()
    }
    final_centroids = select_multi_centroids(selection_data, K, MIN_LD, MAX_LD, id2seq, id2freq)
    CENTROID_JSON_PATH = f"product/centroids_result_{dataset_name}.json"
    with open(CENTROID_JSON_PATH, 'w', encoding='utf-8') as f:
        centroid_records = {}
        for label, selected in final_centroids.items():
            by_id = {v["representative_trace_id"]: v for v in cluster_result[label]["variants"]}
            centroid_records[label] = [
                {key: by_id[tid][key] for key in ("variant_id", "sequence", "frequency")}
                for tid, _ in selected
            ]
        json.dump(centroid_records, f, ensure_ascii=False, indent=2)

    export_path = filter_and_save_log(final_centroids, dataset_name, RAW_XES_PATH)

    return export_path

if __name__ == "__main__":
    DATASETS = [
        {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
        {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
        {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
        {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
        {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
        {"name": "Dataset6", "path": "../data/PermitLog.xes"},
    ]

    for ds in DATASETS:
        ds_name = ds["name"]
        ds_path = ds["path"]
        if os.path.exists(ds_path):
            run_centroid_pipeline(
                dataset_name=ds_name,
                RAW_XES_PATH=ds_path,
            )
        else:
            print(f"【{ds_name}】The original log file does not exist:{ds_path}")

    print("\nAll dataset hyper-instances have been generated!")