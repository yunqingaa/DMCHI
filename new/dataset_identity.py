"""Read dataset identity from XES contents; never infer identity from Dataset1."""
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

BPI2012_NAME = "BPI Challenge 2012"
BPI2012_DOI = "3926db30-f712-4394-aebc-75976070e91f"
BPI2013_NAME = "BPI Challenge 2013"
BPI2013_DOI = "500573e6-accc-4b0c-9576-aa5468b10cee"


def inspect_xes(path):
    source = Path(path).resolve()
    stack, metadata, activities = [], {}, set()
    cases = events = valid_cases = 0
    trace_has_activity = False
    trace_timestamps = 0
    root = None
    for action, elem in ET.iterparse(source, events=("start", "end")):
        tag = elem.tag.split("}")[-1]
        if action == "start":
            stack.append(tag)
            if root is None:
                root = elem
            if tag == "trace":
                trace_has_activity, trace_timestamps = False, 0
            continue
        if len(stack) == 2 and tag in {"string", "int", "date"}:
            metadata[elem.get("key", "")] = elem.get("value", "")
        if tag == "event":
            events += 1
            for child in elem:
                if child.get("key") == "concept:name":
                    activities.add(child.get("value", ""))
                    trace_has_activity = True
                elif child.get("key") == "time:timestamp":
                    trace_timestamps += 1
            elem.clear()
        elif tag == "trace":
            cases += 1
            valid_cases += int(trace_has_activity and trace_timestamps > 1)
            elem.clear()
            # Remove completed traces so the inspection stays bounded in memory.
            root.remove(elem)
        stack.pop()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"source_path": str(source), "source_sha256": digest, "raw_cases": cases,
            "raw_events": events, "raw_activities": len(activities), "valid_cases": valid_cases,
            "activity_vocabulary": sorted(activities), "xes_log_metadata": metadata}


def verify_bpi2012(path):
    report = inspect_xes(path)
    doi = report["xes_log_metadata"].get("meta_3TU:doi", "")
    required = {"A_SUBMITTED", "A_ACCEPTED", "O_CREATED"}
    if (BPI2012_DOI not in doi or not required <= set(report["activity_vocabulary"])
            or (report["raw_cases"], report["raw_events"], report["raw_activities"]) != (13087, 262200, 24)):
        raise ValueError("Dataset identity mismatch: formal ablations require the original BPI Challenge 2012 "
                         f"(13087 cases / 262200 events / 24 activities); inspected {report['source_path']}: "
                         f"{report['raw_cases']} cases / {report['raw_events']} events; DOI={doi!r}")
    return {**report, "dataset": BPI2012_NAME, "dataset_id": "Dataset1", "identity_verified": True}


def verify_bpi2013(path):
    """Validate the supplied BPI2013 incident log, not another 2013 sub-log."""
    report = inspect_xes(path)
    doi = report["xes_log_metadata"].get("meta_3TU:doi", "")
    required = {"Accepted", "Completed", "Queued", "Unmatched"}
    if (BPI2013_DOI not in doi or set(report["activity_vocabulary"]) != required
            or (report["raw_cases"], report["raw_events"], report["raw_activities"]) != (7554, 65533, 4)):
        raise ValueError("Dataset identity mismatch: sensitivity requires the BPI Challenge 2013 incident log "
                         f"(7554 cases / 65533 events / 4 activities); inspected {report['source_path']}: "
                         f"{report['raw_cases']} cases / {report['raw_events']} events; DOI={doi!r}")
    return {**report, "dataset": BPI2013_NAME, "dataset_id": "Dataset2", "identity_verified": True}
