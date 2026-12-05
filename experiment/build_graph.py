import numpy as np
import os
import json
from pm4py.objects.log.importer.xes import importer as xes_importer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from collections import Counter
import Levenshtein
from experiment.Hyper_Instance import  extract_business_meta
# ===================== 配置 =====================
os.makedirs("product", exist_ok=True)
DATASETS = [{"name": f"Dataset{i}"} for i in range(1,7)]

ETA = 0.5
NGRAM_RANGE = (1, 3)
KNN_NEIGHBORS = 5
USE_CONSTRAINT_GRAPH_ADJUSTMENT = False  # paper-aligned default: constraints enter L_con, not adjacency

# ===================== 全局词汇表 =====================
def build_global_vocabs():
    all_ngrams = set()
    all_resources = set()
    for ds in DATASETS:
        xes_file = f"product/centroid_traces_{ds['name']}.xes"
        if not os.path.exists(xes_file):
            continue
        log = xes_importer.apply(xes_file)
        for trace in log:
            acts = [e["concept:name"] for e in trace]
            for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
                for i in range(len(acts) - n + 1):
                    all_ngrams.add(tuple(acts[i:i+n]))
            for e in trace:
                if "org:resource" in e:
                    all_resources.add(e["org:resource"])
    return sorted(all_ngrams), sorted(all_resources)

GLOBAL_NGRAM_VOCAB, GLOBAL_RES_VOCAB = build_global_vocabs()
print(f"全局 n-gram 数: {len(GLOBAL_NGRAM_VOCAB)}, 全局资源数: {len(GLOBAL_RES_VOCAB)}")

# ===================== 特征提取 =====================
def extract_cf(trace):
    vec = np.zeros(len(GLOBAL_NGRAM_VOCAB), dtype=np.float32)
    acts = [e["concept:name"] for e in trace]
    cnt = Counter()
    for n in range(NGRAM_RANGE[0], NGRAM_RANGE[1] + 1):
        for i in range(len(acts) - n + 1):
            cnt[tuple(acts[i:i+n])] += 1
    for i, ng in enumerate(GLOBAL_NGRAM_VOCAB):
        vec[i] = cnt.get(ng, 0)
    return vec

def extract_org(trace):
    vec = np.zeros(len(GLOBAL_RES_VOCAB), dtype=np.float32)
    res_set = {e.get("org:resource", "") for e in trace if "org:resource" in e}
    for i, r in enumerate(GLOBAL_RES_VOCAB):
        if r in res_set:
            vec[i] = 1.0
    return vec

def extract_per(trace):
    times = [e["time:timestamp"] for e in trace if "time:timestamp" in e]
    if len(times) < 2:
        return np.zeros(4, dtype=np.float32)
    durations = [(times[i+1]-times[i]).total_seconds() for i in range(len(times)-1)]
    total = sum(durations)
    mean = np.mean(durations)
    std = np.std(durations) if len(durations) > 1 else 0.0
    wait = sum(durations[i] for i in range(len(durations)) if i % 2 == 1) if len(durations) > 1 else 0.0
    wait_ratio = wait / total if total > 0 else 0.0
    return np.array([np.log1p(total), mean, std, wait_ratio], dtype=np.float32)

# ===================== 加载数据 =====================
def load_data(ds_name):
    log = xes_importer.apply(f"product/centroid_traces_{ds_name}.xes")
    trace_dict = {str(t.attributes.get("case:concept:name", t.attributes.get("concept:name", ""))).strip(): t for t in log}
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
            trace = trace_dict[trace_id]

            cf = extract_cf(trace)
            org = extract_org(trace)
            per = extract_per(trace)
            act_seq = tuple(e["concept:name"] for e in trace)
            meta = extract_business_meta(trace, ds_name)
            res_set = {e.get("org:resource", "") for e in trace if "org:resource" in e}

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

            hyper_list.append({"centroids": centroids})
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
                    dist = Levenshtein.distance("-".join(s1), "-".join(s2))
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
    n = sim.shape[0]
    adj = np.zeros_like(sim, dtype=np.float32)
    k = min(k, max(n - 1, 0))

    for i in range(n):
        # Eq. (17): retain the k nearest neighbors; self-loop is added afterwards.
        order = np.argsort(sim[i])[::-1]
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
def build_multi_view_graph(ds_name):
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

    np.savez(
        f"product/multi_view_graph_{ds_name}.npz",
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
    for ds in DATASETS:
        name = ds["name"]
        if os.path.exists(f"product/centroid_traces_{name}.xes") and os.path.exists(f"product/centroids_result_{name}.json"):
            build_multi_view_graph(name)
        else:
            print(f"跳过 {name}，文件缺失")