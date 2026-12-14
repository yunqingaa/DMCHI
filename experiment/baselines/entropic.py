"""Original entropic clustering, adapted to the common original-case population."""
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np

from .entroclus.entropic_clustering import cluster


def fit_entropic(sequences, n_clusters, *, seed=42, progress=None):
    sequences = [tuple(sequence) for sequence in sequences]
    if any(not seq or any(not isinstance(token, str) for token in seq) for seq in sequences):
        raise ValueError("Entropic clustering requires nonempty activity-token sequences")
    counts = Counter(sequences)
    if not 2 <= n_clusters <= len(counts):
        raise ValueError("Entropic clustering requires 2 <= K <= number of distinct variants")
    # Reserved upstream graph markers must never alias genuine activity names.
    activities = sorted({token for seq in counts for token in seq})
    encoding = {token: f"activity_{i}" for i, token in enumerate(activities)}
    ordered = sorted(counts, key=lambda seq: (-counts[seq], seq))
    encoded = {seq: tuple(encoding[token] for token in seq) for seq in ordered}
    variant_log = {encoded[seq]: counts[seq] for seq in ordered}
    state = random.getstate()
    try:
        random.seed(int(seed))
        with redirect_stdout(io.StringIO()):
            clusters = cluster(variant_log, n_clusters, outputshape="variant_log",
                               variant="regular", initialization="++", opt="trace")
    finally:
        random.setstate(state)
    assignments = {}
    sizes = []
    for label, members in enumerate(clusters):
        if not members:
            raise ValueError("Entropic clustering returned an empty cluster")
        sizes.append(sum(members.values()))
        for variant, frequency in members.items():
            if variant in assignments or variant not in variant_log or frequency != variant_log[variant]:
                raise ValueError("Entropic clustering changed variant membership or frequency")
            assignments[variant] = label
    if set(assignments) != set(variant_log) or len(clusters) != n_clusters:
        raise ValueError("Entropic clustering must cover every original variant exactly once")
    lookup = {seq: assignments[encoded[seq]] for seq in ordered}
    labels = np.asarray([lookup[seq] for seq in sequences], dtype=np.int64)
    source = Path(__file__).parent / "entroclus/source_manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    # Actual source hashes are recorded as well as the original archive hashes.
    manifest["runtime_sources"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in source.parent.glob("*.py")}
    history = [{"stage": "entropic_assignment", "unique_variants": len(counts),
                "original_cases": len(sequences), "cluster_sizes": sizes}]
    if progress:
        progress(history[0])
    return labels, {"variant": "regular", "initialization": "++", "opt": "trace",
                    "unique_variants": len(counts), "cluster_sizes": sizes,
                    "variant_order": "descending_frequency_then_token_tuple",
                    "activity_encoding": encoding, "source": manifest, "history": history}
