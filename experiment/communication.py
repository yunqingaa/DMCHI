from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pm4py.objects.log.importer.xes import importer as xes_importer


DATASETS = [
    {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]

PRODUCT_DIR = "product"
SAVE_DIR = "communication"
FIGURE_DIR = os.path.join(SAVE_DIR, "figures")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

COUNT_EVENTS_FROM_XES = True

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

COLOR_RAW = "#7AA6C2"
COLOR_SINGLE = "#BFD7EA"
COLOR_HYPER = "#F2B880"
COLOR_EVENT_SINGLE = "#8AB17D"
COLOR_EVENT_HYPER = "#E76F51"


def _case_id(trace) -> str:
    return str(
        trace.attributes.get(
            "case:concept:name",
            trace.attributes.get("concept:name", "")
        )
    ).strip()


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator is None or denominator == 0:
        return float("nan")
    try:
        if np.isnan(float(denominator)):
            return float("nan")
    except Exception:
        return float("nan")
    return float(numerator) / float(denominator)


def _safe_pct(numerator: float, denominator: float) -> float:
    return 100.0 * _safe_ratio(numerator, denominator)


def _fmt_float(x: float, ndigits: int = 2) -> str:
    try:
        if np.isnan(float(x)):
            return "--"
        return f"{float(x):.{ndigits}f}"
    except Exception:
        return "--"


def _fmt_int(x: float) -> str:
    try:
        if np.isnan(float(x)):
            return "--"
        return f"{int(round(float(x)))}"
    except Exception:
        return "--"


def _round_numeric_row(row: Dict[str, object], ndigits: int = 4) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for key, value in row.items():
        if key == "Dataset":
            out[key] = value
        else:
            try:
                out[key] = round(float(value), ndigits)
            except Exception:
                out[key] = value
    return out


def load_valid_trace_ids(dataset_name: str) -> Tuple[Optional[set], Optional[int]]:
    feature_path = os.path.join(PRODUCT_DIR, f"multi_view_features_{dataset_name}.npz")
    if not os.path.exists(feature_path):
        print(f"⚠️ Missing feature file: {feature_path}; falling back to raw XES counts.")
        return None, None

    data = np.load(feature_path, allow_pickle=True)
    if "real_ids" in data.files:
        valid_ids = set(str(x).strip() for x in data["real_ids"].tolist())
        return valid_ids, len(valid_ids)
    if "reduced" in data.files:
        return None, int(data["reduced"].shape[0])
    return None, None


def load_centroid_result(dataset_name: str) -> Dict[str, List[Tuple[str, float]]]:
    path = os.path.join(PRODUCT_DIR, f"centroids_result_{dataset_name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing centroid result file: {path}. Run Hyper_Instance.py first.")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    normalized: Dict[str, List[Tuple[str, float]]] = {}
    for cluster_id, centroid_list in raw.items():
        items: List[Tuple[str, float]] = []
        for item in centroid_list:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                tid, freq = item[0], item[1]
            elif isinstance(item, dict) and len(item) == 1:
                tid, freq = next(iter(item.items()))
            else:
                continue
            items.append((str(tid).strip(), float(freq)))
        if items:
            normalized[str(cluster_id)] = items
    return normalized


def count_events_from_raw_log(
    dataset_path: str,
    valid_ids: Optional[set] = None,
) -> Tuple[int, int, Dict[str, int], int, int]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Original XES file does not exist: {dataset_path}")

    variant = xes_importer.Variants.ITERPARSE
    log = xes_importer.apply(dataset_path, variant=variant)

    all_cases = len(log)
    all_events = 0
    valid_cases = 0
    valid_events = 0
    event_count_by_id: Dict[str, int] = {}

    for trace in log:
        tid = _case_id(trace)
        n_events = len(trace)
        all_events += n_events
        event_count_by_id[tid] = n_events
        if valid_ids is None or tid in valid_ids:
            valid_cases += 1
            valid_events += n_events

    return all_cases, all_events, event_count_by_id, valid_cases, valid_events


def count_exported_centroid_traces(dataset_name: str) -> Optional[int]:
    path = os.path.join(PRODUCT_DIR, f"centroid_traces_{dataset_name}.xes")
    if not os.path.exists(path):
        return None
    variant = xes_importer.Variants.ITERPARSE
    log = xes_importer.apply(path, variant=variant)
    return len(log)


def compute_centroid_upload_stats(
    centroids_dict: Dict[str, List[Tuple[str, float]]],
    event_count_by_id: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    hyper_instances = len(centroids_dict)
    single_centroid_ids: List[str] = []
    multi_centroid_ids: List[str] = []

    for _, items in centroids_dict.items():
        if not items:
            continue
        single_centroid_ids.append(items[0][0])
        multi_centroid_ids.extend([tid for tid, _ in items])

    missing_event_ids = 0

    def sum_events(ids: Iterable[str]) -> float:
        nonlocal missing_event_ids
        if event_count_by_id is None:
            return float("nan")
        total = 0
        for tid in ids:
            if tid in event_count_by_id:
                total += event_count_by_id[tid]
            else:
                missing_event_ids += 1
        return float(total)

    multi_refs = len(multi_centroid_ids)
    single_events = sum_events(single_centroid_ids)
    multi_events = sum_events(multi_centroid_ids)

    return {
        "Hyper_Instances": hyper_instances,
        "Upload_Single_Traces": len(single_centroid_ids),
        "Upload_Hyper_Traces": multi_refs,
        "Upload_Hyper_Unique_Traces": len(set(multi_centroid_ids)),
        "Upload_Single_Events": single_events,
        "Upload_Hyper_Events": multi_events,
        "Avg_Centroids_Per_Hyper": _safe_ratio(multi_refs, hyper_instances),
        "Missing_Centroid_Event_IDs": missing_event_ids,
    }


def run_dataset(dataset: Dict[str, str]) -> Dict[str, object]:
    ds_name = dataset["name"]
    ds_path = dataset["path"]
    print(f"\n▶ Processing {ds_name}")

    valid_ids, valid_count_from_features = load_valid_trace_ids(ds_name)
    centroids_dict = load_centroid_result(ds_name)

    if COUNT_EVENTS_FROM_XES:
        try:
            all_cases, all_events, event_count_by_id, valid_cases_xes, valid_events_xes = count_events_from_raw_log(
                ds_path, valid_ids
            )
            raw_upload_traces = valid_count_from_features if valid_count_from_features is not None else valid_cases_xes
            raw_upload_events = valid_events_xes
        except FileNotFoundError as e:
            print(f"⚠️ {e}; event-level metrics will be NaN.")
            all_cases, all_events = np.nan, np.nan
            valid_cases_xes, valid_events_xes = np.nan, np.nan
            event_count_by_id = None
            raw_upload_traces = valid_count_from_features if valid_count_from_features is not None else np.nan
            raw_upload_events = np.nan
    else:
        all_cases, all_events = np.nan, np.nan
        valid_cases_xes, valid_events_xes = np.nan, np.nan
        event_count_by_id = None
        raw_upload_traces = valid_count_from_features if valid_count_from_features is not None else np.nan
        raw_upload_events = np.nan

    stats = compute_centroid_upload_stats(centroids_dict, event_count_by_id)
    exported_count = count_exported_centroid_traces(ds_name)

    single_traces = stats["Upload_Single_Traces"]
    hyper_traces = stats["Upload_Hyper_Traces"]
    single_events = stats["Upload_Single_Events"]
    hyper_events = stats["Upload_Hyper_Events"]

    row = {
        "Dataset": ds_name,
        "Raw_All_Cases": all_cases,
        "Raw_All_Events": all_events,
        "Raw_Valid_Cases_XES": valid_cases_xes,
        "Raw_Valid_Events_XES": valid_events_xes,
        "Upload_Raw_Traces": raw_upload_traces,
        "Upload_Single_Traces": single_traces,
        "Upload_Hyper_Traces": hyper_traces,
        "Upload_Hyper_Unique_Traces": stats["Upload_Hyper_Unique_Traces"],
        "Upload_Raw_Events": raw_upload_events,
        "Upload_Single_Events": single_events,
        "Upload_Hyper_Events": hyper_events,
        "Hyper_Instances": stats["Hyper_Instances"],
        "Avg_Centroids_Per_Hyper": stats["Avg_Centroids_Per_Hyper"],
        "Centroid_XES_Count_Check": exported_count if exported_count is not None else np.nan,
        "Missing_Centroid_Event_IDs": stats["Missing_Centroid_Event_IDs"],
        "Single_Trace_Upload_Ratio(%)": _safe_pct(single_traces, raw_upload_traces),
        "Hyper_Trace_Upload_Ratio(%)": _safe_pct(hyper_traces, raw_upload_traces),
        "Single_Trace_Reduction(%)": 100.0 - _safe_pct(single_traces, raw_upload_traces),
        "Hyper_Trace_Reduction(%)": 100.0 - _safe_pct(hyper_traces, raw_upload_traces),
        "Single_Event_Upload_Ratio(%)": _safe_pct(single_events, raw_upload_events),
        "Hyper_Event_Upload_Ratio(%)": _safe_pct(hyper_events, raw_upload_events),
        "Single_Event_Reduction(%)": 100.0 - _safe_pct(single_events, raw_upload_events),
        "Hyper_Event_Reduction(%)": 100.0 - _safe_pct(hyper_events, raw_upload_events),
        "Hyper_vs_Single_Trace_Overhead": _safe_ratio(hyper_traces, single_traces),
        "Raw_to_Hyper_Trace_Compression_Factor": _safe_ratio(raw_upload_traces, hyper_traces),
        "Raw_to_Single_Trace_Compression_Factor": _safe_ratio(raw_upload_traces, single_traces),
        "Raw_to_Hyper_Event_Compression_Factor": _safe_ratio(raw_upload_events, hyper_events),
    }

    row = _round_numeric_row(row)
    if row.get("Missing_Centroid_Event_IDs", 0) not in (0, 0.0):
        print(f"⚠️ {ds_name}: {row['Missing_Centroid_Event_IDs']} centroid IDs were not found in the raw XES event map.")
    return row


def build_long_format(summary_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, r in summary_df.iterrows():
        ds = r["Dataset"]
        for strategy, traces, events, trace_ratio, event_ratio in [
            ("Raw traces", r["Upload_Raw_Traces"], r["Upload_Raw_Events"], 100.0, 100.0),
            ("Single-centroid", r["Upload_Single_Traces"], r["Upload_Single_Events"], r["Single_Trace_Upload_Ratio(%)"], r["Single_Event_Upload_Ratio(%)"]),
            ("Multi-centroid hyper-instance", r["Upload_Hyper_Traces"], r["Upload_Hyper_Events"], r["Hyper_Trace_Upload_Ratio(%)"], r["Hyper_Event_Upload_Ratio(%)"]),
        ]:
            records.append({
                "Dataset": ds,
                "Strategy": strategy,
                "Upload_Traces": traces,
                "Upload_Events": events,
                "Trace_Upload_Ratio(%)": trace_ratio,
                "Event_Upload_Ratio(%)": event_ratio,
            })
    return pd.DataFrame(records)


def make_paper_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Dataset",
        "Upload_Raw_Traces",
        "Upload_Single_Traces",
        "Upload_Hyper_Traces",
        "Hyper_Trace_Upload_Ratio(%)",
        "Hyper_Event_Upload_Ratio(%)",
        "Hyper_vs_Single_Trace_Overhead",
        "Avg_Centroids_Per_Hyper",
    ]
    table = summary_df[cols].copy()
    table.columns = [
        "Dataset",
        "Raw traces",
        "Single",
        "Hyper",
        "Trace ratio (%)",
        "Event ratio (%)",
        "Hyper/Single",
        "Avg. p",
    ]
    return table


def save_latex_table(summary_df: pd.DataFrame) -> None:
    table = make_paper_table(summary_df)
    body_path = os.path.join(SAVE_DIR, "communication_efficiency_paper_table_body.tex")
    full_path = os.path.join(SAVE_DIR, "communication_efficiency_paper_table.tex")

    with open(body_path, "w", encoding="utf-8") as f:
        f.write(table.to_latex(index=False, escape=False, float_format="%.2f"))

    latex_rows = []
    latex_rows.append(r"\begin{table*}[htbp]")
    latex_rows.append(r"\centering")
    latex_rows.append(r"\caption{Communication efficiency comparison under different upload strategies.}")
    latex_rows.append(r"\label{tab:communication_efficiency}")
    latex_rows.append(r"\resizebox{\textwidth}{!}{%")
    latex_rows.append(r"\begin{tabular}{lrrrrrrr}")
    latex_rows.append(r"\toprule")
    latex_rows.append("Dataset & Raw traces & Single & Hyper & Trace ratio (\\%) & Event ratio (\\%) & Hyper/Single & Avg. $p$ " + r"\\")
    latex_rows.append(r"\midrule")
    for _, r in table.iterrows():
        values = [
            str(r["Dataset"]),
            _fmt_int(r["Raw traces"]),
            _fmt_int(r["Single"]),
            _fmt_int(r["Hyper"]),
            _fmt_float(r["Trace ratio (%)"], 2),
            _fmt_float(r["Event ratio (%)"], 2),
            _fmt_float(r["Hyper/Single"], 2),
            _fmt_float(r["Avg. p"], 2),
        ]
        latex_rows.append(" & ".join(values) + r"\\")
    latex_rows.append(r"\bottomrule")
    latex_rows.append(r"\end{tabular}%")
    latex_rows.append(r"}")
    latex_rows.append(r"\vspace{0.3em}")
    latex_rows.append(r"\parbox{\textwidth}{\footnotesize Note: Single denotes one uploaded centroid trace per valid hyper-instance, while Hyper denotes all selected centroid traces in the multi-centroid hyper-instance representation. Trace ratio and event ratio are computed relative to raw trace upload.}")
    latex_rows.append(r"\end{table*}")

    with open(full_path, "w", encoding="utf-8") as f:
        f.write("\n".join(latex_rows) + "\n")

    print(f"✅ Saved LaTeX table body: {body_path}")
    print(f"✅ Saved paper-ready LaTeX table: {full_path}")


def run_all() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for dataset in DATASETS:
        try:
            rows.append(run_dataset(dataset))
        except Exception as e:
            print(f"❌ {dataset['name']} failed: {e}")

    if not rows:
        raise RuntimeError("No dataset was successfully processed.")

    summary_df = pd.DataFrame(rows)
    long_df = build_long_format(summary_df)

    summary_path = os.path.join(SAVE_DIR, "communication_efficiency_summary.csv")
    long_path = os.path.join(SAVE_DIR, "communication_efficiency_long.csv")
    paper_csv_path = os.path.join(SAVE_DIR, "communication_efficiency_paper_table.csv")

    summary_df.to_csv(summary_path, index=False)
    long_df.to_csv(long_path, index=False)
    make_paper_table(summary_df).to_csv(paper_csv_path, index=False)
    save_latex_table(summary_df)

    print("\n" + "=" * 120)
    print("Communication efficiency summary")
    print("=" * 120)
    print(summary_df.to_string(index=False))
    print(f"\n✅ Saved summary CSV: {summary_path}")
    print(f"✅ Saved long-format CSV: {long_path}")
    print(f"✅ Saved paper table CSV: {paper_csv_path}")

    return summary_df, long_df


def plot_trace_upload_counts(summary_df: pd.DataFrame) -> None:
    datasets = summary_df["Dataset"].tolist()
    x = np.arange(len(datasets))
    width = 0.25

    raw = summary_df["Upload_Raw_Traces"].astype(float).values
    single = summary_df["Upload_Single_Traces"].astype(float).values
    hyper = summary_df["Upload_Hyper_Traces"].astype(float).values

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar(x - width, raw, width, label="Raw traces", color=COLOR_RAW)
    ax.bar(x, single, width, label="Single-centroid", color=COLOR_SINGLE)
    ax.bar(x + width, hyper, width, label="Multi-centroid hyper-instance", color=COLOR_HYPER)

    ax.set_yscale("log")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Uploaded trace count (log scale)")
    ax.set_title("Trace-level communication overhead")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, "fig_comm_trace_upload_counts.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved figure: {path}")


def _annotate_bars(ax, bars, fmt="{:.2f}") -> None:
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def plot_upload_ratios(summary_df: pd.DataFrame) -> None:
    datasets = summary_df["Dataset"].tolist()
    x = np.arange(len(datasets))
    width = 0.35

    single_trace = summary_df["Single_Trace_Upload_Ratio(%)"].astype(float).values
    hyper_trace = summary_df["Hyper_Trace_Upload_Ratio(%)"].astype(float).values
    single_event = summary_df["Single_Event_Upload_Ratio(%)"].astype(float).values
    hyper_event = summary_df["Hyper_Event_Upload_Ratio(%)"].astype(float).values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    b1 = axes[0].bar(x - width / 2, single_trace, width, label="Single-centroid", color=COLOR_SINGLE)
    b2 = axes[0].bar(x + width / 2, hyper_trace, width, label="Multi-centroid", color=COLOR_HYPER)
    axes[0].set_title("Trace-level upload ratio")
    axes[0].set_ylabel("Upload ratio to raw traces (%)")
    axes[0].set_xlabel("Dataset")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)
    _annotate_bars(axes[0], b1)
    _annotate_bars(axes[0], b2)

    b3 = axes[1].bar(x - width / 2, single_event, width, label="Single-centroid", color=COLOR_EVENT_SINGLE)
    b4 = axes[1].bar(x + width / 2, hyper_event, width, label="Multi-centroid", color=COLOR_EVENT_HYPER)
    axes[1].set_title("Event-level upload ratio")
    axes[1].set_ylabel("Upload ratio to raw events (%)")
    axes[1].set_xlabel("Dataset")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False)
    _annotate_bars(axes[1], b3)
    _annotate_bars(axes[1], b4)

    fig.suptitle("Communication compression ratios", y=1.02)
    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, "fig_comm_upload_ratios.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved figure: {path}")


def plot_all(summary_df: pd.DataFrame) -> None:
    plot_trace_upload_counts(summary_df)
    plot_upload_ratios(summary_df)


if __name__ == "__main__":
    print("\n🚀 Running communication efficiency analysis...")
    summary, long_format = run_all()
    plot_all(summary)
    print("\n🎉 Done. Paper-ready figures and LaTeX table have been saved.")
