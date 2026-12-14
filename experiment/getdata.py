from trace_evaluation import trace_id_of
from run_management import managed_experiment, record_step
from pm4py.objects.log.importer.xes import importer as xes_importer
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from collections import Counter, defaultdict
from scipy.stats import entropy
import os

SEED = 42

def ordered_events(trace):
    """Stable timestamp order; undated events follow dated events."""
    return sorted(trace, key=lambda e: (
        e.get("time:timestamp") is None,
        e["time:timestamp"].timestamp() if e.get("time:timestamp") is not None else 0.0,
    ))


def extract_ngram_features(sequence, n_list=[1, 2, 3]):
    ngram_all = []
    for n in n_list:
        if len(sequence) >= n:
            grams = [tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1)]
            ngram_all.extend(grams)
    return Counter(ngram_all)

def compute_organization_features(resource_seq, group_seq=None):
    unique_resources = len(set(resource_seq))
    res_count = Counter(resource_seq)
    res_prob = np.array(list(res_count.values())) / sum(res_count.values()) if sum(res_count.values()) > 0 else np.array([0])
    resource_concentration = entropy(res_prob) if len(res_count.values()) > 0 else 0
    unique_groups = len(set(group_seq)) if group_seq is not None else 0
    group_weight = max(Counter(group_seq).values()) / len(group_seq) if (group_seq and len(group_seq) > 0) else 0
    switch_count = 0
    if group_seq and len(group_seq) > 1:
        for i in range(1, len(group_seq)):
            if group_seq[i] != group_seq[i - 1]:
                switch_count += 1
    cross_department = switch_count / (len(group_seq) - 1) if (group_seq and len(group_seq) > 1) else 0
    return [unique_resources, resource_concentration, unique_groups, group_weight, cross_department]

def compute_performance_features(timestamps):
    timestamps = sorted(timestamps, key=lambda t: t.timestamp())
    if len(timestamps) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    intervals = np.diff([t.timestamp() for t in timestamps])
    mean_interval = float(np.mean(intervals))
    return [float(timestamps[-1].timestamp() - timestamps[0].timestamp()),
            mean_interval, float(np.max(intervals)),
            float(np.std(intervals) / mean_interval) if mean_interval > 0 else 0.0]

def get_feature(dataset,log, original_trace_ids, dataset_name, raw_log_path=None):
    trace_activities = []
    trace_resources = []
    trace_groups = []
    trace_timestamps = []
    valid_trace_ids = []
    for idx, trace in enumerate(log):
        trace = ordered_events(trace)
        acts = [e["concept:name"] for e in trace if "concept:name" in e]
        res = [e.get("org:resource", "Unknown") for e in trace]
        grp = [e.get("org:group", "Unknown") for e in trace]
        ts = [e.get("time:timestamp", None) for e in trace if e.get("time:timestamp") is not None]

        if len(acts) > 0 and len(ts) > 1:
            trace_activities.append(acts)
            trace_resources.append(res)
            trace_groups.append(grp)
            trace_timestamps.append(ts)
            valid_trace_ids.append(original_trace_ids[idx])

    num_traces = len(trace_activities)
    print(f"\nvalid trace num:{num_traces}")

    trace_variants = [tuple(act_list) for act_list in trace_activities]
    seq_frequency = Counter(trace_variants)
    valid_freq = [seq_frequency[seq] for seq in trace_variants]

    ngram_counter = defaultdict(int)
    for acts in trace_activities:
        for gram in extract_ngram_features(acts):
            ngram_counter[gram] += 1
    vocab = [g for g, c in ngram_counter.items() if c >= 2]
    cf_features = []
    for acts in trace_activities:
        gram_cnt = extract_ngram_features(acts)
        feat = [gram_cnt.get(g, 0) for g in vocab]
        norm_feat = np.array(feat) / sum(feat) if sum(feat) != 0 else np.zeros(len(feat))
        cf_features.append(norm_feat)
    cf_matrix = np.array(cf_features)

    org_features = []
    for res, grp in zip(trace_resources, trace_groups):
        feat = compute_organization_features(res, grp)
        org_features.append(feat)
    org_matrix = MinMaxScaler().fit_transform(np.array(org_features))

    perf_features = []
    for ts in trace_timestamps:
        feat = compute_performance_features(ts)
        perf_features.append(feat)
    perf_matrix = MinMaxScaler().fit_transform(np.array(perf_features))

    fused_matrix = np.hstack([cf_matrix, org_matrix, perf_matrix])
    svd = TruncatedSVD(n_components=min(50, fused_matrix.shape[1] - 1), random_state=SEED)
    F = svd.fit_transform(fused_matrix)
    save_path = f'./product/multi_view_features_{dataset}.npz'
    os.makedirs('./product', exist_ok=True)
    activities_obj = np.empty(len(trace_variants), dtype=object)
    activities_obj[:] = trace_variants

    np.savez_compressed(
        save_path,
        feature_schema="time-sorted-token-v3-trace-evaluation",
        performance_feature_names=np.array(["total_time", "mean_interval", "max_interval", "interval_cv"]),
        raw_log_path=os.path.abspath(raw_log_path) if raw_log_path else "",
        cf_features=cf_matrix.astype(np.float32),
        org_features=org_matrix.astype(np.float32),
        per_features=perf_matrix.astype(np.float32),
        reduced=F.astype(np.float32),
        real_ids=np.array(valid_trace_ids, dtype=object),
        activities=activities_obj,
        frequencies=np.array(valid_freq, dtype=np.int32)
    )
    return F, valid_trace_ids

def feature_cache_is_current(path):
    try:
        with np.load(path, allow_pickle=True) as stored:
            return ("feature_schema" in stored.files and
                    str(stored["feature_schema"].item()) == "time-sorted-token-v3-trace-evaluation")
    except (OSError, ValueError, KeyError):
        return False


@record_step
def readfile(dataset,filename):
    dataset_name = os.path.splitext(os.path.basename(filename))[0]

    variant = xes_importer.Variants.ITERPARSE
    log = xes_importer.apply(filename, variant=variant)
    print(f"\n【{dataset_name}】trace num: {len(log)}")

    original_trace_ids = []
    for idx, trace in enumerate(log):
        trace_id = trace_id_of(trace, idx)
        trace_id = str(trace_id)
        original_trace_ids.append(trace_id)

    return get_feature(dataset,log, original_trace_ids, dataset_name, raw_log_path=filename)

if __name__ == '__main__':
    DATASETS = [
        {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
        {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
        {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
        {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
        {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
        {"name": "Dataset6", "path": "../data/PermitLog.xes"},
    ]
    print("=" * 60)
    for ds in DATASETS:
        ds_name = ds["name"]
        ds_path = ds["path"]
        if os.path.exists(ds_path):
            readfile(ds_name,ds_path)
        else:
            print(f"not exist：{ds_path}")

    print("\n🎉 complete-features")