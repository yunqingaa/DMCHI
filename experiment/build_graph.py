from trace_evaluation import trace_id_of
from run_management import managed_experiment, record_step
import hashlib
import numpy as np
import os
import json
from pm4py.objects.log.importer.xes import importer as xes_importer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from collections import Counter
import Levenshtein
try:
    from .Hyper_Instance import extract_business_meta
except ImportError:
    from Hyper_Instance import extract_business_meta
# ===================== 配置 =====================
DATASETS = [{"name": f"Dataset{i}"} for i in range(1,7)]

ETA = 0.5
NGRAM_RANGE = (1, 3)
KNN_NEIGHBORS = 5
USE_CONSTRAINT_GRAPH_ADJUSTMENT = False  # paper-aligned default: constraints enter L_con, not adjacency

# ===================== 全局词汇表 =====================
GLOBAL_NGRAM_VOCAB = []
GLOBAL_RES_VOCAB = []
GLOBAL_VOCAB_HASH = None
GLOBAL_VOCAB_DATASETS = ()
FEATURE_SCHEMA = "time-sorted-token-v3-trace-evaluation"
GRAPH_SCHEMA = "multiview-v4-original-trace-evaluation"
PERFORMANCE_FEATURES = ["total_time", "mean_interval", "max_interval", "interval_cv"]


def ordered_events(trace):
    """Stable timestamp order; undated events follow dated events."""
    return sorted(trace, key=lambda e: (
        e.get("time:timestamp") is None,
        e["time:timestamp"].timestamp() if e.get("time:timestamp") is not None else 0.0,
    ))


def _vocab_names(dataset_names=None):
    values = DATASETS if dataset_names is None else dataset_names
    names = tuple(sorted({v["name"] if isinstance(v, dict) else str(v) for v in values}))
    if not names:
        raise ValueError("Vocabulary requires at least one dataset.")
    return names


def _vocab_digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _vocab_path(names):
    scope = hashlib.sha256(json.dumps(names).encode("utf-8")).hexdigest()[:16]
    return os.path.join("product", f"graph_vocab_{scope}.json")


def build_global_vocabs(dataset_names=None):
    """Collect vocabularies only after every requested centroid XES exists."""
    names = _vocab_names(dataset_names)
    paths = [f"product/centroid_traces_{name}.xes" for name in names]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Generate all requested centroid files first: " + ", ".join(missing))
    all_ngrams, all_resources = set(), set()
    for path in paths:
        for trace in xes_importer.apply(path):
            acts = [str(e["concept:name"]) for e in ordered_events(trace) if "concept:name" in e]
            for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
                all_ngrams.update(tuple(acts[i:i+n]) for i in range(len(acts)-n+1))
            all_resources.update(str(e["org:resource"]) for e in trace if "org:resource" in e)
    if not all_ngrams:
        raise ValueError("Requested centroid files contain no activities.")
    return sorted(all_ngrams), sorted(all_resources)


def initialize_global_vocabs(dataset_names=None, *, rebuild=False):
    """Load a frozen definition, or explicitly create it from a complete scope.

    Parameter sweeps reuse this manifest rather than changing feature columns.
    Rebuild must be requested explicitly and requires rerunning comparable results.
    """
    global GLOBAL_NGRAM_VOCAB, GLOBAL_RES_VOCAB, GLOBAL_VOCAB_HASH, GLOBAL_VOCAB_DATASETS
    names = _vocab_names(dataset_names)
    path = _vocab_path(names)
    if os.path.isfile(path) and not rebuild:
        with open(path, encoding="utf-8") as stream:
            manifest = json.load(stream)
        payload = manifest["definition"]
        digest = _vocab_digest(payload)
        if digest != manifest["sha256"]:
            raise ValueError(f"Vocabulary hash mismatch: {path}")
        if (payload["datasets"] != list(names) or payload["ngram_range"] != list(NGRAM_RANGE)
                or payload["feature_schema"] != FEATURE_SCHEMA):
            raise ValueError(f"Vocabulary schema mismatch; explicitly rebuild: {path}")
    else:
        ngrams, resources = build_global_vocabs(names)
        payload = {"datasets": list(names), "ngram_range": list(NGRAM_RANGE),
                   "feature_schema": FEATURE_SCHEMA, "performance_features": PERFORMANCE_FEATURES,
                   "ngrams": [list(gram) for gram in ngrams], "resources": resources}
        digest = _vocab_digest(payload)
        sources = {}
        for name in names:
            source = f"product/centroid_traces_{name}.xes"
            with open(source, "rb") as stream:
                sources[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {"definition": payload, "sha256": digest, "source_sha256": sources}
        os.makedirs("product", exist_ok=True)
        # Preserve each definition even when the active scope is explicitly rebuilt.
        for target in (path, os.path.join("product", f"graph_vocab_sha256_{digest}.json")):
            with open(target, "w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, indent=2)
    GLOBAL_NGRAM_VOCAB = [tuple(gram) for gram in payload["ngrams"]]
    GLOBAL_RES_VOCAB = payload["resources"]
    GLOBAL_VOCAB_HASH, GLOBAL_VOCAB_DATASETS = digest, names
    return GLOBAL_NGRAM_VOCAB, GLOBAL_RES_VOCAB


def prepare_global_vocabs(dataset_names=None):
    """Prepare reference centroids before initializing the shared scope.

    Called before experiment variants; an existing manifest stays frozen.
    Default reference uses p=5 and all six datasets, independent of sweep order.
    """
    names = _vocab_names(dataset_names)
    if GLOBAL_VOCAB_HASH is not None and GLOBAL_VOCAB_DATASETS == names:
        return GLOBAL_NGRAM_VOCAB, GLOBAL_RES_VOCAB
    if not os.path.isfile(_vocab_path(names)):
        if __package__:
            import importlib
            feature_data = importlib.import_module(".getdata", __package__)
            hyper = importlib.import_module(".Hyper_Instance", __package__)
        else:
            import getdata as feature_data
            import Hyper_Instance as hyper
        from pathlib import Path
        filenames = ["BPI_Challenge_2012.xes", "BPI_Challenge_2013.xes",
                     "BPI_Challenge_2017.xes", "BPI_Challenge_2019.xes",
                     "Hospital Billing.xes", "PermitLog.xes"]
        raw_dir = next((parent / "data" for parent in Path(__file__).resolve().parents
                        if (parent / "data").is_dir()), None)
        for name in names:
            if raw_dir is None or name not in [f"Dataset{i}" for i in range(1, 7)]:
                raise FileNotFoundError(f"Generate centroid_traces_{name}.xes before initialization.")
            raw_path = str(raw_dir / filenames[int(name[7:])-1])
            if not feature_data.feature_cache_is_current(f"product/multi_view_features_{name}.npz"):
                feature_data.readfile(name, raw_path)
            hyper.run_centroid_pipeline(name, raw_path, K=5)
    return initialize_global_vocabs(names)


def require_global_vocabs(ds_name=None):
    if GLOBAL_VOCAB_HASH is None:
        raise RuntimeError("Call initialize_global_vocabs() after generating all centroid files.")
    if ds_name is not None and ds_name not in GLOBAL_VOCAB_DATASETS:
        raise ValueError(f"Dataset {ds_name} is outside the initialized vocabulary scope.")



def graph_cache_is_current(path):
    require_global_vocabs()
    try:
        with np.load(path, allow_pickle=True) as stored:
            required = {"vocab_sha256", "feature_schema", "graph_schema", "knn_neighbors",
                        "dataset_name", "source_sha256_json"}
            if not required.issubset(stored.files):
                return False
            if (str(stored["vocab_sha256"].item()) != GLOBAL_VOCAB_HASH
                    or str(stored["feature_schema"].item()) != FEATURE_SCHEMA
                    or str(stored["graph_schema"].item()) != GRAPH_SCHEMA
                    or int(stored["knn_neighbors"].item()) != KNN_NEIGHBORS):
                return False
            dataset = str(stored["dataset_name"].item())
            recorded = json.loads(stored["source_sha256_json"].item())
            for kind, suffix in (("centroid_traces", "xes"), ("centroids_result", "json"), ("clusters_variants", "json")):
                with open(f"product/{kind}_{dataset}.{suffix}", "rb") as stream:
                    if recorded[kind] != hashlib.file_digest(stream, "sha256").hexdigest():
                        return False
            return True
    except (OSError, ValueError, KeyError):
        return False


def extract_cf(trace):
    require_global_vocabs()
    trace = ordered_events(trace)
    vec = np.zeros(len(GLOBAL_NGRAM_VOCAB), dtype=np.float32)
    acts = [str(e["concept:name"]) for e in trace if "concept:name" in e]
    cnt = Counter()
    for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
        for i in range(len(acts) - n + 1):
            cnt[tuple(acts[i:i+n])] += 1
    for i, ng in enumerate(GLOBAL_NGRAM_VOCAB):
        vec[i] = cnt.get(ng, 0)
    return vec

def extract_org(trace):
    require_global_vocabs()
    vec = np.zeros(len(GLOBAL_RES_VOCAB), dtype=np.float32)
    res_set = {str(e["org:resource"]) for e in trace if "org:resource" in e}
    for i, r in enumerate(GLOBAL_RES_VOCAB):
        if r in res_set:
            vec[i] = 1.0
    return vec

def extract_per(trace):
    timestamps = sorted([e["time:timestamp"] for e in trace if e.get("time:timestamp") is not None],
                        key=lambda t: t.timestamp())
    if len(timestamps) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    intervals = np.diff([t.timestamp() for t in timestamps])
    mean_interval = float(np.mean(intervals))
    return [float(timestamps[-1].timestamp() - timestamps[0].timestamp()),
            mean_interval, float(np.max(intervals)),
            float(np.std(intervals) / mean_interval) if mean_interval > 0 else 0.0]

# ===================== 加载数据 =====================
def load_data(ds_name):
    log = xes_importer.apply(f"product/centroid_traces_{ds_name}.xes")
    trace_dict = {trace_id_of(trace): trace for trace in log}
    with open(f"product/centroids_result_{ds_name}.json", "r") as f:
        centroids_dict = json.load(f)
    return trace_dict, centroids_dict

# ===================== 构建超实例 =====================
def _centroid_stability_weights(centroids, kind):
    """
    View-specific heuristic weights used in Eq. (12)-(13).

    - cf: frequency dominance
    - org: resource-set stability, measured by average Jaccard similarity
    - per: temporal stability, measured by inverse deviation from mean duration
    """
    n = len(centroids)
    if n == 0:
        return []

    if kind == "cf":
        raw = np.array([max(float(c.get("raw_freq", 1.0)), 0.0) for c in centroids], dtype=np.float64)

    elif kind == "org":
        raw = []
        res_sets = [set(c.get("res_set", set())) for c in centroids]
        for i, ri in enumerate(res_sets):
            if n == 1:
                raw.append(1.0)
            else:
                vals = []
                for j, rj in enumerate(res_sets):
                    if i == j:
                        continue
                    union = ri | rj
                    vals.append(len(ri & rj) / len(union) if union else 1.0)
                raw.append(float(np.mean(vals)) if vals else 1.0)
        raw = np.array(raw, dtype=np.float64)

    elif kind == "per":
        durations = np.array([float(c.get("duration", 0.0)) for c in centroids], dtype=np.float64)
        mean_dur = float(np.mean(durations)) if len(durations) > 0 else 0.0
        denom = abs(mean_dur) + 1e-6
        raw = 1.0 / (1.0 + np.abs(durations - mean_dur) / denom)

    else:
        raw = np.ones(n, dtype=np.float64)

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    if raw.sum() <= 0:
        raw = np.ones(n, dtype=np.float64)
    return (raw / raw.sum()).astype(np.float32).tolist()


def build_hyper_instances(trace_dict, centroids_dict, ds_name):
    hyper_list = []
    for cid, centroid_list in centroids_dict.items():
        centroids = []
        for item in centroid_list:
            # centroids_result stores [trace_id, frequency]
            trace_id = str(item[0]).strip()
            raw_freq = float(item[1]) if len(item) > 1 else 1.0

            if trace_id not in trace_dict:
                continue
            trace = ordered_events(trace_dict[trace_id])

            cf = extract_cf(trace)
            org = extract_org(trace)
            per = extract_per(trace)
            act_seq = tuple(e["concept:name"] for e in trace)
            meta = extract_business_meta(trace, ds_name)
            res_set = {str(e["org:resource"]) for e in trace if "org:resource" in e}

            duration = sum(
                [(trace[i + 1]["time:timestamp"] - trace[i]["time:timestamp"]).total_seconds()
                 for i in range(len(trace) - 1) if
                 "time:timestamp" in trace[i] and "time:timestamp" in trace[i + 1]]
            ) if len(trace) > 1 else 0.0

            centroids.append({
                "trace_id": trace_id,
                "cf_feat": cf,
                "org_feat": org,
                "per_feat": per,
                "act_seq": act_seq,
                "res_set": res_set,
                "duration": duration,
                "meta": meta,
                "raw_freq": raw_freq,
            })

        if centroids:
            w_cf = _centroid_stability_weights(centroids, "cf")
            w_org = _centroid_stability_weights(centroids, "org")
            w_per = _centroid_stability_weights(centroids, "per")
            for idx, c in enumerate(centroids):
                c["freq"] = w_cf[idx]
                c["res_stability"] = w_org[idx]
                c["time_stability"] = w_per[idx]

            hyper_list.append({"cluster_id": str(cid), "centroids": centroids})
    return hyper_list

# ===================== 聚合特征 =====================
def _normalize_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.maximum(weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones_like(weights, dtype=np.float64)
    return (weights / weights.sum()).astype(np.float32)


def aggregate_features(hyper_list):
    if not hyper_list:
        raise ValueError("Cannot construct an empty graph")
    n = len(hyper_list)
    X_cf = np.zeros((n, len(GLOBAL_NGRAM_VOCAB)), dtype=np.float32)
    X_org = np.zeros((n, len(GLOBAL_RES_VOCAB)), dtype=np.float32)
    X_per = np.zeros((n, 4), dtype=np.float32)

    for i, inst in enumerate(hyper_list):
        cs = inst["centroids"]

        # Eq. (12)-(13): weighted centroid aggregation in each view.
        w_cf = _normalize_weights([c["freq"] for c in cs])
        w_org = _normalize_weights([c["res_stability"] for c in cs])
        w_per = _normalize_weights([c["time_stability"] for c in cs])

        X_cf[i] = np.sum(w_cf[:, None] * np.array([c["cf_feat"] for c in cs]), axis=0)
        X_org[i] = np.sum(w_org[:, None] * np.array([c["org_feat"] for c in cs]), axis=0)
        X_per[i] = np.sum(w_per[:, None] * np.array([c["per_feat"] for c in cs]), axis=0)

    # Keep the existing standardization step for stable GAT training.
    X_cf = StandardScaler().fit_transform(X_cf)
    X_org = StandardScaler().fit_transform(X_org)
    X_per = StandardScaler().fit_transform(X_per)
    return X_cf, X_org, X_per

# ===================== 相似度计算 =====================
def _unit_normalize_matrix(X):
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return X / norm


def _pearson_similarity(x, y):
    """Eq. (16): s = (1 + rho) / 2, with robust handling of constant vectors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        rho = 0.0
    else:
        rho = float(np.corrcoef(x, y)[0, 1])
        if np.isnan(rho):
            rho = 0.0
    return float(np.clip((1.0 + rho) / 2.0, 0.0, 1.0))


def compute_similarities(hyper_list, X_cf, X_org, X_per):
    n = len(hyper_list)
    expected = (len(GLOBAL_NGRAM_VOCAB), len(GLOBAL_RES_VOCAB), 4)
    for name, matrix, width in zip(("cf", "org", "per"), (X_cf, X_org, X_per), expected):
        if matrix.shape != (n, width) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {name} feature matrix: expected {(n, width)}, got {matrix.shape}")
    S_cf = np.zeros((n, n), dtype=np.float32)
    S_org = np.zeros((n, n), dtype=np.float32)
    S_per = np.zeros((n, n), dtype=np.float32)

    X_org_unit = _unit_normalize_matrix(X_org)

    for i in range(n):
        seqs_i = [c["act_seq"] for c in hyper_list[i]["centroids"]]
        res_i = set().union(*[c["res_set"] for c in hyper_list[i]["centroids"]])

        for j in range(i, n):
            if i == j:
                S_cf[i, j] = S_org[i, j] = S_per[i, j] = 1.0
                continue

            seqs_j = [c["act_seq"] for c in hyper_list[j]["centroids"]]
            res_j = set().union(*[c["res_set"] for c in hyper_list[j]["centroids"]])

            # Eq. (14): control-flow similarity using minimum normalized edit distance.
            min_norm_ld = 1.0
            for s1 in seqs_i:
                for s2 in seqs_j:
                    dist = Levenshtein.distance(list(s1), list(s2))
                    norm = max(len(s1), len(s2), 1)
                    min_norm_ld = min(min_norm_ld, dist / norm)
            S_cf[i, j] = float(np.clip(1.0 - min_norm_ld, 0.0, 1.0))
            S_cf[j, i] = S_cf[i, j]

            # Eq. (15): organizational similarity = eta * Jaccard + (1-eta) * inner product.
            union = res_i | res_j
            jaccard = len(res_i & res_j) / len(union) if len(union) > 0 else 0.0
            # The inner product is computed after L2 normalization and mapped to [0, 1].
            inner = float(np.dot(X_org_unit[i], X_org_unit[j]))
            inner = float(np.clip((inner + 1.0) / 2.0, 0.0, 1.0))
            S_org[i, j] = float(np.clip(ETA * jaccard + (1.0 - ETA) * inner, 0.0, 1.0))
            S_org[j, i] = S_org[i, j]

            # Eq. (16): performance similarity from Pearson correlation.
            S_per[i, j] = _pearson_similarity(X_per[i], X_per[j])
            S_per[j, i] = S_per[i, j]

    return S_cf, S_org, S_per


# ===================== KNN 邻接矩阵（非负+自环） =====================
def build_knn_adj(sim, k):
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1] or not np.isfinite(sim).all():
        raise ValueError("Similarity must be a finite square matrix")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    n = sim.shape[0]
    adj = np.zeros_like(sim, dtype=np.float32)
    k = min(k, max(n - 1, 0))

    for i in range(n):
        # Eq. (17): retain the k nearest neighbors; self-loop is added afterwards.
        order = np.lexsort((np.arange(n), -sim[i]))
        idx = [j for j in order if j != i][:k]
        adj[i, idx] = sim[i, idx]

    adj = (adj + adj.T) / 2.0
    np.fill_diagonal(adj, 1.0)
    return adj.astype(np.float32)

def aggregate_hyper_meta(hyper_list, ds_name):
    hyper_meta = []

    for inst in hyper_list:
        centroids = inst["centroids"]
        metas = [c["meta"] for c in centroids]

        path_counter = Counter([m["path_signature"] for m in metas])
        main_path = path_counter.most_common(1)[0][0]

        resource_union = set()
        for m in metas:
            resource_union.update(m["resource_set"])

        meta = {
            "main_path": main_path,
            "resource_union": sorted(list(resource_union)),
        }

        if ds_name == "Dataset1":
            status_counter = Counter([m.get("final_status", "other") for m in metas])
            offer_counter = Counter([m.get("offer_pattern", "none") for m in metas])

            meta["final_status"] = status_counter.most_common(1)[0][0]
            meta["offer_pattern"] = offer_counter.most_common(1)[0][0]



        elif ds_name == "Dataset2":

            valid_status = [m.get("final_status", "other") for m in metas if m.get("final_status", "other") != "other"]

            if len(valid_status) > 0:

                final_status = Counter(valid_status).most_common(1)[0][0]

            else:

                final_status = "other"

            org_counter = Counter([m.get("org_signature", "unknown") for m in metas])

            durations = [m.get("duration", 0.0) for m in metas]

            avg_duration = float(np.mean(durations)) if len(durations) > 0 else 0.0

            meta["final_status"] = final_status

            meta["org_signature"] = org_counter.most_common(1)[0][0]

            meta["duration_bucket"] = duration_bucket(avg_duration)


        elif ds_name == "Dataset3":
            valid_status = [m.get("final_status", "other") for m in metas if m.get("final_status", "other") != "other"]
            if len(valid_status) > 0:
                final_status = Counter(valid_status).most_common(1)[0][0]
            else:
                final_status = "other"

            offer_counter = Counter([m.get("offer_pattern", "none") for m in metas])
            org_counter = Counter([m.get("org_signature", "unknown") for m in metas])
            rework_counter = Counter([m.get("rework_flag", 0) for m in metas])

            durations = [m.get("duration", 0.0) for m in metas]
            avg_duration = float(np.mean(durations)) if len(durations) > 0 else 0.0

            meta["final_status"] = final_status
            meta["offer_pattern"] = offer_counter.most_common(1)[0][0]
            meta["org_signature"] = org_counter.most_common(1)[0][0]
            meta["rework_flag"] = rework_counter.most_common(1)[0][0]
            meta["duration_bucket"] = duration_bucket(avg_duration)

        elif ds_name == "Dataset4":
            valid_status = [m.get("final_status", "other") for m in metas if m.get("final_status", "other") != "other"]
            meta["final_status"] = Counter(valid_status).most_common(1)[0][0] if len(valid_status) > 0 else "other"

            pattern_counter = Counter([m.get("process_pattern", "none") for m in metas])
            org_counter = Counter([m.get("org_signature", "unknown") for m in metas])
            rework_counter = Counter([m.get("rework_flag", 0) for m in metas])

            durations = [m.get("duration", 0.0) for m in metas]
            avg_duration = float(np.mean(durations)) if len(durations) > 0 else 0.0

            meta["process_pattern"] = pattern_counter.most_common(1)[0][0]
            meta["org_signature"] = org_counter.most_common(1)[0][0]
            meta["rework_flag"] = rework_counter.most_common(1)[0][0]
            meta["duration_bucket"] = duration_bucket(avg_duration)

        elif ds_name == "Dataset5":
            valid_status = [m.get("final_status", "other") for m in metas if m.get("final_status", "other") != "other"]
            meta["final_status"] = Counter(valid_status).most_common(1)[0][0] if len(valid_status) > 0 else "other"

            pattern_counter = Counter([m.get("billing_pattern", "none") for m in metas])
            org_counter = Counter([m.get("org_signature", "unknown") for m in metas])
            rework_counter = Counter([m.get("rework_flag", 0) for m in metas])

            durations = [m.get("duration", 0.0) for m in metas]
            avg_duration = float(np.mean(durations)) if len(durations) > 0 else 0.0

            meta["billing_pattern"] = pattern_counter.most_common(1)[0][0]
            meta["org_signature"] = org_counter.most_common(1)[0][0]
            meta["rework_flag"] = rework_counter.most_common(1)[0][0]
            meta["duration_bucket"] = duration_bucket(avg_duration)

        elif ds_name == "Dataset6":
            valid_status = [m.get("final_status", "other") for m in metas if m.get("final_status", "other") != "other"]
            meta["final_status"] = Counter(valid_status).most_common(1)[0][0] if len(valid_status) > 0 else "other"

            pattern_counter = Counter([m.get("permit_pattern", "none") for m in metas])
            org_counter = Counter([m.get("org_signature", "unknown") for m in metas])
            rework_counter = Counter([m.get("rework_flag", 0) for m in metas])

            durations = [m.get("duration", 0.0) for m in metas]
            avg_duration = float(np.mean(durations)) if len(durations) > 0 else 0.0

            meta["permit_pattern"] = pattern_counter.most_common(1)[0][0]
            meta["org_signature"] = org_counter.most_common(1)[0][0]
            meta["rework_flag"] = rework_counter.most_common(1)[0][0]
            meta["duration_bucket"] = duration_bucket(avg_duration)

        hyper_meta.append(meta)
    return hyper_meta

def is_must_link_bpi2012(a, b):
    score = 0
    if a["final_status"] == b["final_status"]:
        score += 1
    if a["main_path"] == b["main_path"]:
        score += 1
    if a["offer_pattern"] == b["offer_pattern"]:
        score += 1

    return score >= 2

def is_cannot_link_bpi2012(a, b, path_thresh=0.5):
    """
    更高精度的 BPI2012 cannot-link:
    必须同时满足：
    1) 最终结果强冲突
    2) 主路径差异明显
    3) offer 生命周期冲突
    """
    strong_status_conflict = (
        (a["final_status"] == "accepted" and b["final_status"] in ["declined", "cancelled"]) or
        (b["final_status"] == "accepted" and a["final_status"] in ["declined", "cancelled"])
    )

    path_dist = normalized_path_distance(a["main_path"], b["main_path"])
    strong_path_conflict = path_dist >= path_thresh

    strong_offer_conflict = offer_pattern_conflict(a, b)

    return strong_status_conflict and strong_path_conflict and strong_offer_conflict




def is_must_link_bpi2013(a, b):
    same_path = a.get("main_path", "") == b.get("main_path", "")
    same_org = a.get("org_signature", "unknown") == b.get("org_signature", "unknown")
    same_duration = a.get("duration_bucket", "unknown") == b.get("duration_bucket", "unknown")

    # 第一优先：路径+组织一致
    if same_path and same_org:
        return True

    # 第二优先：路径+时长桶一致
    if same_path and same_duration:
        return True

    return False

def is_cannot_link_bpi2013(a, b, path_thresh=0.55):
    path_conflict = normalized_path_distance(
        a.get("main_path", ""),
        b.get("main_path", "")
    ) >= path_thresh

    org_conflict = a.get("org_signature", "unknown") != b.get("org_signature", "unknown")

    duration_conflict = (
        a.get("duration_bucket", "unknown") != "unknown" and
        b.get("duration_bucket", "unknown") != "unknown" and
        a.get("duration_bucket", "unknown") != b.get("duration_bucket", "unknown")
    )

    # 更保守：路径必须明显不同，并且组织和时长至少有一个冲突
    return path_conflict and (org_conflict and duration_conflict)
def is_must_link_bpi2017(a, b):
    same_status = a.get("final_status", "other") == b.get("final_status", "other")
    same_path = a.get("main_path", "") == b.get("main_path", "")
    same_offer = a.get("offer_pattern", "none") == b.get("offer_pattern", "none")
    same_org = a.get("org_signature", "unknown") == b.get("org_signature", "unknown")

    score = 0
    if same_status:
        score += 1
    if same_path:
        score += 1
    if same_offer:
        score += 1
    if same_org:
        score += 1

    # 第一版高精度
    return score >= 3
def offer_pattern_conflict_bpi2017(a, b):
    oa = a.get("offer_pattern", "none")
    ob = b.get("offer_pattern", "none")

    a_accept = "O_Accepted" in oa
    b_accept = "O_Accepted" in ob

    a_reject = ("O_Refused" in oa) or ("O_Cancelled" in oa)
    b_reject = ("O_Refused" in ob) or ("O_Cancelled" in ob)

    return (a_accept and b_reject) or (b_accept and a_reject)


def is_cannot_link_bpi2017(a, b, path_thresh=0.45):
    status_conflict = (
        (a.get("final_status", "other") == "accepted" and b.get("final_status", "other") in ["cancelled", "refused"]) or
        (b.get("final_status", "other") == "accepted" and a.get("final_status", "other") in ["cancelled", "refused"])
    )

    path_conflict = normalized_path_distance(a.get("main_path", ""), b.get("main_path", "")) >= path_thresh
    offer_conflict = offer_pattern_conflict_bpi2017(a, b)
    org_conflict = a.get("org_signature", "unknown") != b.get("org_signature", "unknown")

    # 高精度版本：结局冲突 + 路径冲突 + (offer冲突或组织冲突)
    return status_conflict and path_conflict and (offer_conflict or org_conflict)

def is_must_link_bpi2019(a, b):
    same_status = a.get("final_status", "other") == b.get("final_status", "other")
    same_path = a.get("main_path", "") == b.get("main_path", "")
    same_pattern = a.get("process_pattern", "none") == b.get("process_pattern", "none")
    same_org = a.get("org_signature", "unknown") == b.get("org_signature", "unknown")

    score = 0
    if same_status:
        score += 1
    if same_path:
        score += 1
    if same_pattern:
        score += 1
    if same_org:
        score += 1

    return score >= 3

def process_pattern_conflict_bpi2019(a, b):
    pa = a.get("process_pattern", "none")
    pb = b.get("process_pattern", "none")

    a_clear = "Clear Invoice" in pa
    b_clear = "Clear Invoice" in pb

    a_delete = "Delete Purchase Order Item" in pa
    b_delete = "Delete Purchase Order Item" in pb

    a_inv_cancel = "Cancel Invoice Receipt" in pa
    b_inv_cancel = "Cancel Invoice Receipt" in pb

    a_goods_cancel = "Cancel Goods Receipt" in pa
    b_goods_cancel = "Cancel Goods Receipt" in pb

    # 清账 vs 删除 / 取消 是较强冲突
    return (
        (a_clear and (b_delete or b_inv_cancel or b_goods_cancel)) or
        (b_clear and (a_delete or a_inv_cancel or a_goods_cancel))
    )


def is_cannot_link_bpi2019(a, b, path_thresh=0.45):
    status_a = a.get("final_status", "other")
    status_b = b.get("final_status", "other")

    status_conflict = (
        (status_a == "cleared" and status_b in ["deleted", "invoice_cancelled", "goods_cancelled"]) or
        (status_b == "cleared" and status_a in ["deleted", "invoice_cancelled", "goods_cancelled"]) or
        (status_a == "goods_recorded" and status_b == "goods_cancelled") or
        (status_b == "goods_recorded" and status_a == "goods_cancelled") or
        (status_a == "invoice_recorded" and status_b == "invoice_cancelled") or
        (status_b == "invoice_recorded" and status_a == "invoice_cancelled")
    )

    path_conflict = normalized_path_distance(a.get("main_path", ""), b.get("main_path", "")) >= path_thresh
    pattern_conflict = process_pattern_conflict_bpi2019(a, b)
    org_conflict = a.get("org_signature", "unknown") != b.get("org_signature", "unknown")

    return status_conflict and path_conflict and (pattern_conflict or org_conflict)

def is_must_link_hospital_bill(a, b):
    same_status = a.get("final_status", "other") == b.get("final_status", "other")
    same_path = a.get("main_path", "") == b.get("main_path", "")
    same_pattern = a.get("billing_pattern", "none") == b.get("billing_pattern", "none")
    same_org = a.get("org_signature", "unknown") == b.get("org_signature", "unknown")

    score = 0
    if same_status:
        score += 1
    if same_path:
        score += 1
    if same_pattern:
        score += 1
    if same_org:
        score += 1

    return score >= 3
def billing_pattern_conflict_hospital_bill(a, b):
    pa = a.get("billing_pattern", "none")
    pb = b.get("billing_pattern", "none")

    a_billed = "BILLED" in pa
    b_billed = "BILLED" in pb

    a_delete = "DELETE" in pa
    b_delete = "DELETE" in pb

    a_storno = "STORNO" in pa
    b_storno = "STORNO" in pb

    a_reject = "REJECT" in pa
    b_reject = "REJECT" in pb

    a_code_ok = "CODE OK" in pa
    b_code_ok = "CODE OK" in pb

    a_code_nok = "CODE NOK" in pa
    b_code_nok = "CODE NOK" in pb

    return (
        (a_billed and (b_delete or b_storno or b_reject)) or
        (b_billed and (a_delete or a_storno or a_reject)) or
        (a_code_ok and (b_code_nok or b_reject)) or
        (b_code_ok and (a_code_nok or a_reject))
    )


def is_cannot_link_hospital_bill(a, b, path_thresh=0.45):
    status_a = a.get("final_status", "other")
    status_b = b.get("final_status", "other")

    status_conflict = (
        (status_a == "billed" and status_b in ["deleted", "storno", "rejected"]) or
        (status_b == "billed" and status_a in ["deleted", "storno", "rejected"]) or
        (status_a == "coded_ok" and status_b in ["coded_nok", "rejected"]) or
        (status_b == "coded_ok" and status_a in ["coded_nok", "rejected"])
    )

    path_conflict = normalized_path_distance(a.get("main_path", ""), b.get("main_path", "")) >= path_thresh
    pattern_conflict = billing_pattern_conflict_hospital_bill(a, b)
    org_conflict = a.get("org_signature", "unknown") != b.get("org_signature", "unknown")

    return status_conflict and path_conflict and (pattern_conflict or org_conflict)

def is_must_link_permit_log(a, b):
    same_status = a.get("final_status", "other") == b.get("final_status", "other")
    same_path = a.get("main_path", "") == b.get("main_path", "")
    same_pattern = a.get("permit_pattern", "none") == b.get("permit_pattern", "none")
    same_org = a.get("org_signature", "unknown") == b.get("org_signature", "unknown")

    score = 0
    if same_status:
        score += 1
    if same_path:
        score += 1
    if same_pattern:
        score += 1
    if same_org:
        score += 1

    return score >= 3

def permit_pattern_conflict(a, b):
    pa = a.get("permit_pattern", "none")
    pb = b.get("permit_pattern", "none")

    a_paid = "Payment Handled" in pa
    b_paid = "Payment Handled" in pb

    a_submit = "Permit SUBMITTED by EMPLOYEE" in pa or "Declaration SUBMITTED by EMPLOYEE" in pa
    b_submit = "Permit SUBMITTED by EMPLOYEE" in pb or "Declaration SUBMITTED by EMPLOYEE" in pb

    a_req_pay = "Request Payment" in pa or "Request For Payment SUBMITTED by EMPLOYEE" in pa
    b_req_pay = "Request Payment" in pb or "Request For Payment SUBMITTED by EMPLOYEE" in pb

    # 已付款 与 仅提交/待付款 是明显模式冲突
    return (
        (a_paid and (b_submit or b_req_pay)) or
        (b_paid and (a_submit or a_req_pay))
    )


def is_cannot_link_permit_log(a, b, path_thresh=0.45):
    status_a = a.get("final_status", "other")
    status_b = b.get("final_status", "other")

    status_conflict = (
        (status_a == "paid" and status_b in ["rejected", "missing", "saved"]) or
        (status_b == "paid" and status_a in ["rejected", "missing", "saved"]) or
        (status_a == "final_approved" and status_b == "rejected") or
        (status_b == "final_approved" and status_a == "rejected")
    )

    path_conflict = normalized_path_distance(a.get("main_path", ""), b.get("main_path", "")) >= path_thresh
    pattern_conflict = permit_pattern_conflict(a, b)
    org_conflict = a.get("org_signature", "unknown") != b.get("org_signature", "unknown")

    return status_conflict and path_conflict and (pattern_conflict or org_conflict)

def normalized_path_distance(path_a, path_b):
    if not path_a or not path_b:
        return 1.0
    ld = Levenshtein.distance(path_a, path_b)
    return ld / max(len(path_a), len(path_b), 1)

def offer_pattern_conflict(a, b):
    """
    更保守的 offer 生命周期冲突判断
    """
    oa = a.get("offer_pattern", "none")
    ob = b.get("offer_pattern", "none")

    # 一个明显接受，一个明显非接受
    a_accept = "O_ACCEPTED" in oa
    b_accept = "O_ACCEPTED" in ob

    a_reject = ("O_DECLINED" in oa) or ("O_CANCELLED" in oa)
    b_reject = ("O_DECLINED" in ob) or ("O_CANCELLED" in ob)

    return (a_accept and b_reject) or (b_accept and a_reject)

def duration_bucket(d):
    if d <= 0:
        return "unknown"
    if d < 24 * 3600:
        return "short"
    elif d < 7 * 24 * 3600:
        return "medium"
    else:
        return "long"

def build_business_constraints(hyper_meta, ds_name, max_ml=5000, max_cl=5000):
    must_link = []
    cannot_link = []
    n = len(hyper_meta)
    if ds_name == "Dataset2":
        from collections import Counter
        print("Dataset2 final_status distribution:",
              Counter([m.get("final_status", "other") for m in hyper_meta]))
    for i in range(n):
        for j in range(i + 1, n):
            if ds_name == "Dataset1":
                if len(must_link) < max_ml and is_must_link_bpi2012(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_bpi2012(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            elif ds_name == "Dataset2":
                if len(must_link) < max_ml and is_must_link_bpi2013(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_bpi2013(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            elif ds_name == "Dataset3":
                if len(must_link) < max_ml and is_must_link_bpi2017(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_bpi2017(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            elif ds_name == "Dataset4":
                if len(must_link) < max_ml and is_must_link_bpi2019(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_bpi2019(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            elif ds_name == "Dataset5":
                if len(must_link) < max_ml and is_must_link_hospital_bill(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_hospital_bill(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            elif ds_name == "Dataset6":
                if len(must_link) < max_ml and is_must_link_permit_log(hyper_meta[i], hyper_meta[j]):
                    must_link.append((i, j))
                elif len(cannot_link) < max_cl and is_cannot_link_permit_log(hyper_meta[i], hyper_meta[j]):
                    cannot_link.append((i, j))

            if len(must_link) >= max_ml and len(cannot_link) >= max_cl:
                break

    return np.array(must_link, dtype=np.int64), np.array(cannot_link, dtype=np.int64)

def inject_constraints_safe(adj, must_link, cannot_link, alpha=0.2):
    adj = adj.copy()

    # ===== must-link：只增强已有边 =====
    for i, j in must_link:
        if adj[i, j] > 0:
            adj[i, j] += alpha
            adj[j, i] += alpha

    # ===== cannot-link：直接断边 =====
    for i, j in cannot_link:
        if adj[i, j] > 0:
            adj[i, j] = 0.0
            adj[j, i] = 0.0

    return adj
# ===================== 主函数 =====================
@record_step
def build_multi_view_graph(ds_name, *, output_path=None, run_id=""):
    require_global_vocabs(ds_name)
    print(f"\n cope with {ds_name} ...")
    trace_dict, centroids_dict = load_data(ds_name)
    hyper_list = build_hyper_instances(trace_dict, centroids_dict, ds_name)

    X_cf, X_org, X_per = aggregate_features(hyper_list)
    S_cf, S_org, S_per = compute_similarities(hyper_list, X_cf, X_org, X_per)
    A_cf = build_knn_adj(S_cf, KNN_NEIGHBORS)
    A_org = build_knn_adj(S_org, KNN_NEIGHBORS)
    A_per = build_knn_adj(S_per, KNN_NEIGHBORS)



    hyper_meta = aggregate_hyper_meta(hyper_list, ds_name)

    must_link_pairs, cannot_link_pairs = build_business_constraints(hyper_meta, ds_name)

    # Paper-aligned default: pairwise rules are used as L_con during training.
    # Set USE_CONSTRAINT_GRAPH_ADJUSTMENT=True only for an additional ablation.
    if USE_CONSTRAINT_GRAPH_ADJUSTMENT:
        A_cf = inject_constraints_safe(A_cf, must_link_pairs, cannot_link_pairs)

    actual_valid_traces = -1
    feature_file = f"product/multi_view_features_{ds_name}.npz"
    if os.path.isfile(feature_file):
        with np.load(feature_file, allow_pickle=True) as features:
            if "real_ids" in features.files:
                actual_valid_traces = len(features["real_ids"])
    representative_counts = {str(key): len(items) for key, items in centroids_dict.items()}
    with open(f"product/clusters_variants_{ds_name}.json", encoding="utf-8") as stream:
        subclusters = json.load(stream)
    node_cluster_ids = [instance["cluster_id"] for instance in hyper_list]
    trace_node_map = {}
    for index, cluster in enumerate(node_cluster_ids):
        if cluster not in subclusters:
            raise ValueError(f"Missing local membership for graph node {cluster}")
        for item in subclusters[cluster]:
            for trace_id in item:
                trace_id = str(trace_id)
                if trace_id in trace_node_map:
                    raise ValueError(f"Overlapping local subclusters: {trace_id}")
                trace_node_map[trace_id] = index
    with np.load(feature_file, allow_pickle=True) as original:
        trace_ids = [str(tid) for tid in original["real_ids"].tolist()]
    if len(set(trace_ids)) != len(trace_ids) or set(trace_ids) != set(trace_node_map):
        raise ValueError("Graph must cover every valid original trace exactly once; regenerate full-coverage local subclusters")
    source_hashes = {}
    for kind, suffix in (("centroid_traces", "xes"), ("centroids_result", "json"), ("clusters_variants", "json")):
        with open(f"product/{kind}_{ds_name}.{suffix}", "rb") as stream:
            source_hashes[kind] = hashlib.file_digest(stream, "sha256").hexdigest()
    output_path = output_path or f"product/multi_view_graph_{ds_name}.npz"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    np.savez(
        output_path,
        actual_valid_traces=actual_valid_traces,
        representative_counts_json=json.dumps(representative_counts, sort_keys=True),
        node_cluster_ids=np.asarray(node_cluster_ids),
        trace_ids=np.asarray(trace_ids),
        trace_node_index=np.asarray([trace_node_map[tid] for tid in trace_ids], dtype=np.int64),
        dataset_name=ds_name,
        graph_schema=GRAPH_SCHEMA,
        knn_neighbors=KNN_NEIGHBORS,
        graph_run_id=run_id,
        feature_dimensions=np.array([X_cf.shape[1], X_org.shape[1], X_per.shape[1]]),
        source_sha256_json=json.dumps(source_hashes, sort_keys=True),
        vocab_sha256=GLOBAL_VOCAB_HASH,
        vocab_datasets=np.array(GLOBAL_VOCAB_DATASETS),
        feature_schema=FEATURE_SCHEMA,
        performance_feature_names=np.array(PERFORMANCE_FEATURES),
        cf_feat=X_cf,
        org_feat=X_org,
        per_feat=X_per,
        adj_cf=A_cf,
        adj_org=A_org,
        adj_per=A_per,
        must_link_pairs=must_link_pairs,
        cannot_link_pairs=cannot_link_pairs
    )
    print(f"Saved {ds_name} successfully, number of nodes {len(hyper_list)}")
    print(f"must-link: {len(must_link_pairs)}, cannot-link: {len(cannot_link_pairs)}")

if __name__ == "__main__":
    initialize_global_vocabs()
    for ds in DATASETS:
        name = ds["name"]
        if os.path.exists(f"product/centroid_traces_{name}.xes") and os.path.exists(f"product/centroids_result_{name}.json"):
            build_multi_view_graph(name)
        else:
            print(f"跳过 {name}，文件缺失")