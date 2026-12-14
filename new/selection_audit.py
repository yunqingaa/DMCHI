"""Auditable representative selection with exact local token-distance distributions."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))

import numpy as np
from baselines.sequence_kmedoids import exact_distance_matrix


def prepare_candidate_tables(subsets, id2seq, id2freq, output_dir, distance_bytes=2*1024**3):
    tables = {}
    variant_hist = Counter()
    trace_hist = Counter()
    for node in sorted(subsets, key=str):
        unique = {}
        local_ids = set()
        for entry in subsets[node]:
            if len(entry) != 1:
                raise ValueError("Each member must contain one original ID")
            tid = str(next(iter(entry)))
            if tid not in id2seq or tid not in id2freq or isinstance(id2seq[tid], str):
                raise ValueError("Missing authoritative sequence/frequency or non-token sequence")
            frequency = id2freq[tid]
            if not isinstance(frequency, (int, np.integer)) or frequency < 1:
                raise ValueError("Authoritative frequencies must be positive integers")
            seq = tuple(id2seq[tid]); local_ids.add(tid)
            if not seq:
                continue
            candidate = (tid, int(frequency))
            if seq not in unique or (-candidate[1], tid) < (-unique[seq][1], unique[seq][0]):
                unique[seq] = candidate
        if not unique:
            raise ValueError("Every fixed local subset needs a nonempty activity variant")
        sequences = sorted(unique)
        candidates = [unique[seq] for seq in sequences]
        directory = Path(output_dir) / hashlib.sha256(str(node).encode()).hexdigest()[:16]
        distances = exact_distance_matrix(sequences, directory, max_bytes=distance_bytes)
        centrality = np.zeros(len(sequences), dtype=float)
        counts = Counter(tuple(id2seq[tid]) for tid in local_ids)
        for i in range(len(sequences)):
            count = counts[sequences[i]]
            trace_hist[0] += count*(count-1)//2
            for j in range(i+1, len(sequences)):
                distance = int(distances[i,j])
                centrality[i] += distance/(len(sequences)-1)
                centrality[j] += distance/(len(sequences)-1)
                variant_hist[distance] += 1
                trace_hist[distance] += count*counts[sequences[j]]
        order = sorted(range(len(candidates)), key=lambda i: (-candidates[i][1], centrality[i], sequences[i], candidates[i][0]))
        tables[str(node)] = {"candidates": candidates, "order": order, "distances": distances,
                             "local_original_cases": len(local_ids)}
    return tables, {"unique_variant_pairs": dict(sorted(variant_hist.items())),
                    "original_trace_pairs": dict(sorted(trace_hist.items()))}


def close_candidate_tables(tables):
    for table in tables.values():
        matrix = table["distances"]
        if isinstance(matrix, np.memmap):
            matrix._mmap.close()


def select_with_audit(tables, p_max, min_ld, max_ld):
    if isinstance(p_max, bool) or not isinstance(p_max, int) or p_max < 1 or not 0 <= min_ld < max_ld:
        raise ValueError("Require positive p_max and strict 0<=d_min<d_max")
    selected = {}; records = []
    for node, table in tables.items():
        chosen = []
        record = {"local_subset": node, "unique_candidates": len(table["order"]),
            "examined_candidates": 0, "distance_checked_candidates": 0, "selection_distance_lookups": 0,
            "lower_rejected_candidates": 0, "upper_rejected_candidates": 0,
            "both_rejected_candidates": 0, "lower_only_rejected_candidates": 0, "upper_only_rejected_candidates": 0}
        for i in table["order"]:
            if len(chosen) >= p_max:
                break
            record["examined_candidates"] += 1
            values = [int(table["distances"][i,j]) for j in chosen]
            record["selection_distance_lookups"] += len(values)
            record["distance_checked_candidates"] += int(bool(values))
            lower, upper = any(d <= min_ld for d in values), any(d >= max_ld for d in values)
            record["lower_rejected_candidates"] += int(lower)
            record["upper_rejected_candidates"] += int(upper)
            record["both_rejected_candidates"] += int(lower and upper)
            record["lower_only_rejected_candidates"] += int(lower and not upper)
            record["upper_only_rejected_candidates"] += int(upper and not lower)
            if not lower and not upper:
                chosen.append(i)
        selected[node] = [table["candidates"][i] for i in chosen]
        record.update(selected_representatives=len(chosen), capacity_not_examined_candidates=len(table["order"])-record["examined_candidates"])
        records.append(record)
    totals = {key: sum(record[key] for record in records) for key in records[0] if key != "local_subset"}
    checked = totals["distance_checked_candidates"]
    totals.update(hyper_instances=len(selected),
        lower_rejection_rate=totals["lower_rejected_candidates"]/checked if checked else 0.,
        upper_rejection_rate=totals["upper_rejected_candidates"]/checked if checked else 0.)
    return selected, records, totals


def histogram_summary(histogram):
    pairs = sorted((int(distance), int(count)) for distance,count in histogram.items() if count)
    total = sum(count for _,count in pairs)
    if not total:
        return {"pair_count": 0}
    distances = np.array([distance for distance,_ in pairs]); counts = np.array([count for _,count in pairs], dtype=np.int64)
    cumulative = counts.cumsum()
    result = {"pair_count": total, "minimum": int(distances[0]), "maximum": int(distances[-1]),
              "mean": float(np.dot(distances,counts)/total)}
    for label, quantile in (("q05",.05),("q25",.25),("median",.5),("q75",.75),("q95",.95)):
        result[label] = int(distances[np.searchsorted(cumulative, max(1,int(np.ceil(quantile*total))))])
    return result
