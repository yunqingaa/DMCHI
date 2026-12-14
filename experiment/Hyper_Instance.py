from trace_evaluation import trace_id_of
from run_management import managed_experiment, record_step
import numpy as np
import json
import Levenshtein
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances
from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.objects.log.obj import EventLog
import os

os.makedirs("product", exist_ok=True)
from collections import Counter

SEED = 42
REQUIRE_FULL_TRACE_COVERAGE = True

def compress_path(events):
    compressed = []
    last = None
    for e in events:
        if e != last:
            compressed.append(e)
        last = e
    return compressed

def get_bpi2012_final_status(events):
    terminal_events = [e for e in events if e in {
        "A_ACCEPTED", "A_DECLINED", "A_CANCELLED",
        "O_ACCEPTED", "O_DECLINED", "O_CANCELLED"
    }]
    if not terminal_events:
        return "other"

    last = terminal_events[-1]
    if "ACCEPTED" in last:
        return "accepted"
    elif "DECLINED" in last:
        return "declined"
    elif "CANCELLED" in last:
        return "cancelled"
    return "other"

def get_bpi2012_offer_pattern(events):
    flags = {
        "O_CREATED": int("O_CREATED" in events),
        "O_SENT": int("O_SENT" in events),
        "O_ACCEPTED": int("O_ACCEPTED" in events),
        "O_DECLINED": int("O_DECLINED" in events),
        "O_CANCELLED": int("O_CANCELLED" in events),
    }
    return flags

def get_bpi2013_final_status(events):
    if len(events) == 0:
        return "other"

    last = events[-1]

    mapping = {
        "Completed": "completed",
        "Accepted": "accepted",
    }

    return mapping.get(last, "other")


def get_bpi2013_org_signature(trace):
    """
    优先使用 org:group；若没有，则退化到 org:resource。
    """
    groups = [str(e.get("org:group", "")).strip()
              for e in trace
              if "org:group" in e and str(e.get("org:group", "")).strip() != ""]

    resources = [str(e.get("org:resource", "")).strip()
                 for e in trace
                 if "org:resource" in e and str(e.get("org:resource", "")).strip() != ""]

    if len(groups) > 0:
        top_groups = [g for g, _ in Counter(groups).most_common(2)]
        return "|".join(top_groups)

    if len(resources) > 0:
        top_resources = [r for r, _ in Counter(resources).most_common(2)]
        return "|".join(top_resources)

    return "unknown"


def get_bpi2013_rework_flag(events):
    cnt = Counter(events)
    return int(any(v > 1 for v in cnt.values()))

def get_bpi2017_final_status(events):
    if len(events) == 0:
        return "other"

    # 只看 O_ 终态事件
    terminal_events = [e for e in events if e.startswith("O_")]
    if len(terminal_events) == 0:
        return "other"

    last = terminal_events[-1]

    mapping = {
        "O_Accepted": "accepted",
        "O_Cancelled": "cancelled",
        "O_Refused": "refused",
        "O_Returned": "returned",
        "O_Sent (mail and online)": "sent",
        "O_Sent (online only)": "sent",
    }

    return mapping.get(last, "other")


def get_bpi2017_offer_pattern(events):
    key_offer_events = [
        "O_Create Offer",
        "O_Created",
        "O_Sent (mail and online)",
        "O_Sent (online only)",
        "O_Returned",
        "O_Accepted",
        "O_Cancelled",
        "O_Refused",
    ]

    present = [ev for ev in key_offer_events if ev in events]
    return "|".join(present) if len(present) > 0 else "none"


def get_bpi2017_org_signature(trace):
    groups = [str(e.get("org:group", "")).strip()
              for e in trace
              if "org:group" in e and str(e.get("org:group", "")).strip() != ""]

    resources = [str(e.get("org:resource", "")).strip()
                 for e in trace
                 if "org:resource" in e and str(e.get("org:resource", "")).strip() != ""]

    if len(groups) > 0:
        top_groups = [g for g, _ in Counter(groups).most_common(2)]
        return "|".join(top_groups)

    if len(resources) > 0:
        top_resources = [r for r, _ in Counter(resources).most_common(2)]
        return "|".join(top_resources)

    return "unknown"


def get_bpi2017_rework_flag(events):
    # Returned 视为一种 rework 迹象
    if "O_Returned" in events:
        return 1

    cnt = Counter(events)
    return int(any(v > 1 for v in cnt.values()))

def get_bpi2019_final_status(events):
    if len(events) == 0:
        return "other"

    last = events[-1]

    mapping = {
        "Clear Invoice": "cleared",
        "Delete Purchase Order Item": "deleted",
        "Cancel Invoice Receipt": "invoice_cancelled",
        "Cancel Goods Receipt": "goods_cancelled",
        "Record Invoice Receipt": "invoice_recorded",
        "Record Goods Receipt": "goods_recorded",
        "Remove Payment Block": "payment_unblocked",
        "Block Purchase Order Item": "blocked",
        "Record Service Entry Sheet": "service_recorded",
        "Create Purchase Order Item": "created",
    }

    return mapping.get(last, "other")

def get_bpi2019_process_pattern(events):
    key_events = [
        "Create Purchase Order Item",
        "Record Goods Receipt",
        "Record Invoice Receipt",
        "Clear Invoice",
        "Delete Purchase Order Item",
        "Cancel Invoice Receipt",
        "Cancel Goods Receipt",
        "Record Service Entry Sheet",
        "Remove Payment Block",
        "Block Purchase Order Item",
    ]

    present = [ev for ev in key_events if ev in events]
    return "|".join(present) if len(present) > 0 else "none"


def get_bpi2019_org_signature(trace):
    groups = [str(e.get("org:group", "")).strip()
              for e in trace
              if "org:group" in e and str(e.get("org:group", "")).strip() != ""]

    resources = [str(e.get("org:resource", "")).strip()
                 for e in trace
                 if "org:resource" in e and str(e.get("org:resource", "")).strip() != ""]

    if len(groups) > 0:
        top_groups = [g for g, _ in Counter(groups).most_common(2)]
        return "|".join(top_groups)

    if len(resources) > 0:
        top_resources = [r for r, _ in Counter(resources).most_common(2)]
        return "|".join(top_resources)

    return "unknown"


def get_bpi2019_rework_flag(events):
    # Change / Cancel / repeated record 行为都视为一种 rework signal
    if any(ev.startswith("Change ") or ev.startswith("Cancel ") for ev in events):
        return 1

    cnt = Counter(events)
    return int(any(v > 1 for v in cnt.values()))

def get_hospital_bill_final_status(events):
    if len(events) == 0:
        return "other"

    last = events[-1]

    mapping = {
        "BILLED": "billed",
        "DELETE": "deleted",
        "STORNO": "storno",
        "REJECT": "rejected",
        "FIN": "finalized",
        "CODE OK": "coded_ok",
        "CODE NOK": "coded_nok",
        "NEW": "new",
        "RELEASE": "released",
        "EMPTY": "empty",
        "MANUAL": "manual",
        "JOIN-PAT": "joined",
        "SET STATUS": "status_set",
        "CHANGE DIAGN": "diagn_changed",
    }

    return mapping.get(last, "other")


def get_hospital_bill_pattern(events):
    key_events = [
        "NEW",
        "FIN",
        "RELEASE",
        "CODE OK",
        "CODE NOK",
        "BILLED",
        "DELETE",
        "REOPEN",
        "STORNO",
        "REJECT",
        "CHANGE DIAGN",
        "MANUAL",
        "JOIN-PAT",
        "SET STATUS",
    ]
    present = [ev for ev in key_events if ev in events]
    return "|".join(present) if len(present) > 0 else "none"


def get_hospital_bill_org_signature(trace):
    groups = [str(e.get("org:group", "")).strip()
              for e in trace
              if "org:group" in e and str(e.get("org:group", "")).strip() != ""]

    resources = [str(e.get("org:resource", "")).strip()
                 for e in trace
                 if "org:resource" in e and str(e.get("org:resource", "")).strip() != ""]

    if len(groups) > 0:
        top_groups = [g for g, _ in Counter(groups).most_common(2)]
        return "|".join(top_groups)

    if len(resources) > 0:
        top_resources = [r for r, _ in Counter(resources).most_common(2)]
        return "|".join(top_resources)

    return "unknown"


def get_hospital_bill_rework_flag(events):
    if "REOPEN" in events:
        return 1
    cnt = Counter(events)
    return int(any(v > 1 for v in cnt.values()))

def get_permit_log_final_status(events):
    if len(events) == 0:
        return "other"

    last = events[-1]

    if last == "Payment Handled":
        return "paid"
    elif "REJECTED" in last:
        return "rejected"
    elif "FINAL_APPROVED" in last:
        return "final_approved"
    elif "APPROVED" in last:
        return "approved"
    elif "SAVED" in last:
        return "saved"
    elif "MISSING" in last:
        return "missing"
    elif last == "Send Reminder":
        return "reminded"
    elif last == "Request Payment":
        return "payment_requested"
    elif last == "End trip":
        return "trip_finished"
    else:
        return "other"

def get_permit_log_pattern(events):
    key_events = [
        "Start trip",
        "End trip",
        "Permit SUBMITTED by EMPLOYEE",
        "Permit FINAL_APPROVED by SUPERVISOR",
        "Permit APPROVED by ADMINISTRATION",
        "Permit APPROVED by BUDGET OWNER",
        "Declaration SUBMITTED by EMPLOYEE",
        "Declaration FINAL_APPROVED by SUPERVISOR",
        "Declaration APPROVED by ADMINISTRATION",
        "Request Payment",
        "Request For Payment SUBMITTED by EMPLOYEE",
        "Payment Handled",
        "Send Reminder",
        "REOPEN"
    ]

    present = [ev for ev in key_events if ev in events]
    return "|".join(present) if len(present) > 0 else "none"

def get_permit_log_org_signature(trace):
    groups = [str(e.get("org:group", "")).strip()
              for e in trace
              if "org:group" in e and str(e.get("org:group", "")).strip() != ""]

    resources = [str(e.get("org:resource", "")).strip()
                 for e in trace
                 if "org:resource" in e and str(e.get("org:resource", "")).strip() != ""]

    if len(groups) > 0:
        top_groups = [g for g, _ in Counter(groups).most_common(2)]
        return "|".join(top_groups)

    if len(resources) > 0:
        top_resources = [r for r, _ in Counter(resources).most_common(2)]
        return "|".join(top_resources)

    return "unknown"

def get_permit_log_rework_flag(events):
    if "REOPEN" in events or "Send Reminder" in events:
        return 1
    cnt = Counter(events)
    return int(any(v > 1 for v in cnt.values()))

def get_trace_duration_seconds(trace):
    times = [e.get("time:timestamp", None) for e in trace if e.get("time:timestamp", None) is not None]
    if len(times) < 2:
        return 0.0
    return float((times[-1] - times[0]).total_seconds())

def extract_business_meta(trace, ds_name):
    acts = [e["concept:name"] for e in trace if "concept:name" in e]
    resources = [e.get("org:resource", "Unknown") for e in trace if "org:resource" in e]

    if ds_name in ["Dataset1", "Dataset3"]:
        core_events = [e for e in acts if e.startswith("A_") or e.startswith("O_")]
    else:
        core_events = acts

    path_signature = "-".join(compress_path(core_events))

    meta = {
        "path_signature": path_signature,
        "resource_set": sorted(list(set(resources))),
    }

    if ds_name == "Dataset1":
        meta["final_status"] = get_bpi2012_final_status(acts)
        offer_flags = get_bpi2012_offer_pattern(acts)
        meta["offer_pattern"] = "_".join([k for k, v in offer_flags.items() if v == 1]) or "none"

    elif ds_name == "Dataset2":
        meta["final_status"] = get_bpi2013_final_status(acts)
        meta["org_signature"] = get_bpi2013_org_signature(trace)
        meta["rework_flag"] = get_bpi2013_rework_flag(acts)
        meta["duration"] = get_trace_duration_seconds(trace)

    elif ds_name == "Dataset3":
        meta["final_status"] = get_bpi2017_final_status(acts)
        meta["offer_pattern"] = get_bpi2017_offer_pattern(acts)
        meta["org_signature"] = get_bpi2017_org_signature(trace)
        meta["rework_flag"] = get_bpi2017_rework_flag(acts)
        meta["duration"] = get_trace_duration_seconds(trace)

    elif ds_name == "Dataset4":
        meta["final_status"] = get_bpi2019_final_status(acts)
        meta["process_pattern"] = get_bpi2019_process_pattern(acts)
        meta["org_signature"] = get_bpi2019_org_signature(trace)
        meta["rework_flag"] = get_bpi2019_rework_flag(acts)
        meta["duration"] = get_trace_duration_seconds(trace)

    elif ds_name == "Dataset5":
        meta["final_status"] = get_hospital_bill_final_status(acts)
        meta["billing_pattern"] = get_hospital_bill_pattern(acts)
        meta["org_signature"] = get_hospital_bill_org_signature(trace)
        meta["rework_flag"] = get_hospital_bill_rework_flag(acts)
        meta["duration"] = get_trace_duration_seconds(trace)

    elif ds_name == "Dataset6":
        meta["final_status"] = get_permit_log_final_status(acts)
        meta["permit_pattern"] = get_permit_log_pattern(acts)
        meta["org_signature"] = get_permit_log_org_signature(trace)
        meta["rework_flag"] = get_permit_log_rework_flag(acts)
        meta["duration"] = get_trace_duration_seconds(trace)

    return meta

def generate_fine_grained_clusters(dataset_name,OVER_CLUSTER_NUM=None, MIN_SAMPLES=3, MAX_AVG_DISTANCE=1.5):
    os.makedirs("result", exist_ok=True)
    FEATURE_PATH = f"product/multi_view_features_{dataset_name}.npz"
    with np.load(FEATURE_PATH, allow_pickle=True) as archive:
        data = {name: archive[name] for name in ("feature_schema", "reduced", "real_ids", "frequencies", "activities") if name in archive.files}
    if "feature_schema" not in data or str(data["feature_schema"].item()) != "time-sorted-token-v3-trace-evaluation":
        raise ValueError("Obsolete features; regenerate with getdata.readfile().")

    F = data['reduced']

    num_traces = F.shape[0]

    if OVER_CLUSTER_NUM is None:
        OVER_CLUSTER_NUM = get_adaptive_overcluster_num(num_traces)

    print(f"✅ Feature loading complete | Total number of trajectories: {num_traces}")
    print(f"📌 Adaptive Ko = {OVER_CLUSTER_NUM}")

    real_trace_ids = [str(tid) for tid in data['real_ids']]
    trace_frequencies = [int(freq) for freq in data['frequencies']]

    print(f"✅ Feature loading complete | Total number of trajectories: {F.shape[0]}")
    OVER_CLUSTER_NUM = min(int(OVER_CLUSTER_NUM), num_traces)
    kmeans = KMeans(n_clusters=OVER_CLUSTER_NUM, random_state=SEED, n_init="auto")
    cluster_labels = kmeans.fit_predict(F)
    centroids = kmeans.cluster_centers_

    clusters_variants = {}
    new_cluster_id = 0
    for cluster_id in range(OVER_CLUSTER_NUM):
        sample_indices = np.where(cluster_labels == cluster_id)[0]
        sample_size = len(sample_indices)
        if sample_size == 0:
            continue
        if sample_size < MIN_SAMPLES and not REQUIRE_FULL_TRACE_COVERAGE:
            continue
        cluster_features = F[sample_indices]
        distances = pairwise_distances(cluster_features, [centroids[cluster_id]]).flatten()
        avg_dist = np.mean(distances)
        if avg_dist > MAX_AVG_DISTANCE and not REQUIRE_FULL_TRACE_COVERAGE:
            continue

        cluster_result = [ {str(real_trace_ids[idx]): trace_frequencies[idx]} for idx in sample_indices ]
        # cluster_result = [{real_trace_ids[idx]: trace_frequencies[idx]} for idx in sample_indices]
        clusters_variants[str(new_cluster_id)] = cluster_result
        new_cluster_id += 1
    CLUSTER_TEMP_PATH = f"product/clusters_variants_{dataset_name}.json"
    with open(CLUSTER_TEMP_PATH, 'w', encoding='utf-8') as f:
        json.dump(clusters_variants, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    print(f"🎯 【{dataset_name}】Clustering complete | Number of valid subclusters: {len(clusters_variants)}")
    print("=" * 60)
    return clusters_variants, CLUSTER_TEMP_PATH

def load_trace_mapping(dataset_name):
    FEATURE_PATH = f"product/multi_view_features_{dataset_name}.npz"
    with np.load(FEATURE_PATH, allow_pickle=True) as archive:
        data = {name: archive[name] for name in ("feature_schema", "reduced", "real_ids", "frequencies", "activities") if name in archive.files}
    if "feature_schema" not in data or str(data["feature_schema"].item()) != "time-sorted-token-v3-trace-evaluation":
        raise ValueError("Obsolete features; regenerate with getdata.readfile().")
    real_ids = [str(tid) for tid in data['real_ids'].tolist()]
    activities = data['activities'].tolist()
    if any(isinstance(seq, str) for seq in activities):
        raise ValueError('Legacy string activities detected; regenerate features with getdata.readfile().')
    activities = [tuple(seq) for seq in activities]
    frequencies = [int(f) for f in data['frequencies'].tolist()]
    id2seq = {tid: seq for tid, seq in zip(real_ids, activities)}
    id2freq = {tid: freq for tid, freq in zip(real_ids, frequencies)}
    return id2seq, id2freq

def calculate_edit_distance(seq1, seq2):
    if isinstance(seq1, str) or isinstance(seq2, str):
        raise TypeError('Activity sequences must contain tokens, not joined strings.')
    return Levenshtein.distance(list(seq1), list(seq2))

def sort_centroids_by_frequency(centro_by_cluster):
    """Sort clusters stably; preserve the deterministic candidate ranking within each."""
    labels = sorted(centro_by_cluster,
                    key=lambda label: (-sum(freq for _, freq in centro_by_cluster[label]), str(label)))
    return {label: list(centro_by_cluster[label]) for label in labels}

def select_multi_centroids(data, k, min_ld, max_ld, id2seq, id2freq):
    """Use feature frequencies and deterministic tie breaks; bounds are strict."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not (0 <= min_ld < max_ld):
        raise ValueError("Require 0 <= min_ld < max_ld")
    centroids = {}
    for cluster_id in sorted(data, key=str):
        unique = {}
        for item in data[cluster_id]:
            if len(item) != 1:
                raise ValueError("Each candidate must contain exactly one trace ID")
            tid = str(next(iter(item)))
            if tid not in id2seq or tid not in id2freq:
                raise KeyError(f"Missing sequence or authoritative frequency for {tid}")
            if isinstance(id2seq[tid], str):
                raise TypeError("Activity sequences must contain tokens")
            seq, frequency = tuple(id2seq[tid]), id2freq[tid]
            if not isinstance(frequency, (int, np.integer)) or frequency < 1:
                raise ValueError(f"Invalid feature frequency for {tid}: {frequency}")
            if not seq:
                continue
            candidate = (tid, int(frequency))
            if seq not in unique or (-candidate[1], tid) < (-unique[seq][1], unique[seq][0]):
                unique[seq] = candidate
        candidates = sorted(unique.values(), key=lambda x: (tuple(id2seq[x[0]]), x[0]))
        centrality = {tid: 0.0 for tid, _ in candidates}
        if len(candidates) > 1:
            for index, (tid, _) in enumerate(candidates):
                for other, _ in candidates[index + 1:]:
                    dist = calculate_edit_distance(id2seq[tid], id2seq[other])
                    centrality[tid] += dist / (len(candidates) - 1)
                    centrality[other] += dist / (len(candidates) - 1)
        candidates.sort(key=lambda x: (-x[1], centrality[x[0]], tuple(id2seq[x[0]]), x[0]))
        selected = []
        for candidate in candidates:
            if len(selected) >= k:
                break
            if all(min_ld < calculate_edit_distance(id2seq[candidate[0]], id2seq[tid]) < max_ld
                   for tid, _ in selected):
                selected.append(candidate)
        centroids[cluster_id] = selected
    return sort_centroids_by_frequency(centroids)

def filter_and_save_log(centroid_data, dataset_name, raw_log_path):
    centroid_ids = set()
    for cluster in centroid_data.values():
        for tid, _ in cluster:
            centroid_ids.add(str(tid).strip())
    print(f"\n✅ 【{dataset_name}】Total number of centroid trajectories to be screened：{len(centroid_ids)}")
    if len(centroid_ids) == 0:
        print("No centroid ID found, exiting export")
        stale = f"product/centroid_traces_{dataset_name}.xes"
        if os.path.isfile(stale):
            os.remove(stale)
        raise ValueError(f"No centroid traces selected for {dataset_name}")

    EXPORT_XES_PATH = f"product/centroid_traces_{dataset_name}.xes"
    log = xes_importer.apply(raw_log_path)
    filtered_traces = []
    for position, trace in enumerate(log):
        tid = trace_id_of(trace, position)
        if tid in centroid_ids:
            trace.attributes["concept:name"] = tid
            filtered_traces.append(trace)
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

@record_step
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
    id2seq, id2freq = load_trace_mapping(dataset_name)
    final_centroids = select_multi_centroids(cluster_result, K, MIN_LD, MAX_LD, id2seq, id2freq)
    CENTROID_JSON_PATH = f"product/centroids_result_{dataset_name}.json"
    with open(CENTROID_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_centroids, f, ensure_ascii=False, indent=2)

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