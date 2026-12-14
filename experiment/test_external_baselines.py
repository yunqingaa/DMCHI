from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
import inspect
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import Levenshtein
import numpy as np
import pandas as pd
import pm4py
from pm4py.objects.log.obj import EventLog, Trace, Event
from sklearn.preprocessing import StandardScaler
import torch

from baselines.sequence_kmedoids import condense_sequences, exact_distance_matrix, weighted_pam, fit_sequence_kmedoids
from baselines.deep_clustering import (DECConfig, MTCConfig, fit_dec, fit_mtc, dec_target,
    normalize_gcn, GraphConvolution, spectral_trace, MTCBudgetExceeded)
import baselines.deep_clustering as deep
import external_baselines as suite
import population


def tiny_log(path, count=18):
    log = EventLog()
    for index in range(count):
        trace = Trace(attributes={"concept:name": f"case_{index:03d}"})
        group = index % 3
        for position, activity in enumerate(("start", f"task_{group}", "end")):
            trace.append(Event({"concept:name": activity, "org:resource": f"resource_{group}",
                "time:timestamp": datetime(2020, 1, 1, tzinfo=timezone.utc)
                + timedelta(seconds=index * 20 + position * (group + 1))}))
        log.append(trace)
    pm4py.write_xes(log, str(path), show_progress_bar=False)


class SequenceMedoidTests(unittest.TestCase):
    def test_tokens_weights_and_original_case_objective(self):
        sequences = [("A-B", "C"), ("A", "B-C"), ("A-B", "C"), ("A",), ("B",), ("C", "D")]
        variants, inverse, weights = condense_sequences(sequences)
        self.assertEqual(weights.sum(), len(sequences))
        with tempfile.TemporaryDirectory(dir=Path.cwd().resolve()) as folder:
            matrix = exact_distance_matrix(variants, folder)
            a, b = variants.index(("A-B", "C")), variants.index(("A", "B-C"))
            self.assertEqual(matrix[a, b], 2)
            labels, medoids, history, converged = weighted_pam(matrix, weights, 2, seed=42, max_iter=30)
            original_objective = sum(min(Levenshtein.distance(sequence, variants[m]) for m in medoids) for sequence in sequences)
            self.assertEqual(history[-1]["objective"], original_objective)
            self.assertTrue(converged)
            self.assertTrue(all(a["objective"] >= b["objective"] for a, b in zip(history, history[1:])))
            # Verify the returned local optimum against every possible single swap.
            for position in range(2):
                for candidate in range(len(variants)):
                    if candidate in medoids:
                        continue
                    alternative = medoids.copy(); alternative[position] = candidate
                    objective = float(weights @ matrix[:, alternative].min(axis=1))
                    self.assertGreaterEqual(objective, original_objective)
            np.testing.assert_array_equal(labels[inverse][0], labels[inverse][2])
            del matrix

    def test_distance_cache_and_deterministic_raw_labels(self):
        sequences = [("A",), ("B",), ("C",), ("A", "B")] * 2
        with tempfile.TemporaryDirectory(dir=Path.cwd().resolve()) as folder:
            first, a = fit_sequence_kmedoids(sequences, 2, seed=17, output_dir=Path(folder) / "one")
            second, b = fit_sequence_kmedoids(sequences, 2, seed=17, output_dir=Path(folder) / "two")
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(a["medoid_original_row_indices"], b["medoid_original_row_indices"])
            self.assertEqual(len(first), len(sequences))
            self.assertEqual(a["unique_variants"], 4)


class NativeLearningTests(unittest.TestCase):
    def test_dec_global_target_kl_only_and_final_student_assignment(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(-2, .2, (6, 4)), rng.normal(2, .2, (6, 4))]).astype(np.float32)
        cfg = DECConfig(hidden_dims=(8, 6), latent_dim=2, pretrain_epochs=2, epochs=3,
                        batch_size=4, min_epochs=10, n_init=2)
        with patch.object(deep, "dec_target", wraps=dec_target) as target:
            labels, detail = fit_dec(X, 2, seed=42, config=cfg, device="cpu")
        self.assertTrue(all(call.args[0].shape == (len(X), 2) for call in target.call_args_list))
        np.testing.assert_array_equal(labels, detail["soft_assignments"].argmax(axis=1))
        self.assertTrue(detail["decoder_frozen_in_refinement"])
        self.assertTrue(all(row["reconstruction_weight"] == 0 for row in detail["history"] if row["stage"] == "dec_refinement"))
        labels2, detail2 = fit_dec(X, 2, seed=42, config=cfg, device="cpu")
        np.testing.assert_array_equal(labels, labels2)
        np.testing.assert_array_equal(detail["embedding"], detail2["embedding"])

    def test_mtc_gcn_formula_gradient_and_resource_guard(self):
        adjacency = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
        features = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        layer = GraphConvolution(2, 2)
        normalized = normalize_gcn(adjacency)
        degree = torch.diag(adjacency.sum(dim=1).rsqrt())
        expected = degree @ adjacency @ degree @ features @ layer.weight + layer.bias
        torch.testing.assert_close(layer(normalized, features), expected)
        raw = torch.tensor([[0., .2, .7], [.2, 0., .4], [.7, .4, 0.]], requires_grad=True)
        corrected = torch.autograd.grad(spectral_trace(raw, 1, "soft_adjacency"), raw)[0]
        source = torch.autograd.grad(spectral_trace(raw, 1, "source_detached"), raw)[0]
        self.assertGreater(float(corrected.abs().sum()), 0)
        self.assertEqual(float(source.abs().sum()), 0)
        views = [np.ones((12, 2), dtype=np.float32)] * 3
        with self.assertRaises(MTCBudgetExceeded):
            fit_mtc(views, 2, seed=1, config=MTCConfig(memory_gib=1e-8), device="cpu")

    def test_mtc_native_three_view_training_without_dgl(self):
        rng = np.random.default_rng(9)
        views = [rng.uniform(0, 3, (8, width)).astype(np.float32) for width in (3, 4, 5)]
        cfg = MTCConfig(knn=2, hidden_dims_view=(4, 3), hidden_dims_fused=(3, 2),
                        pretrain_epochs=1, epochs=2, memory_gib=.1, n_init=2)
        events = []
        labels, detail = fit_mtc(views, 2, seed=17, config=cfg, device="cpu", progress=events.append)
        self.assertEqual(labels.shape, (8,))
        self.assertEqual(detail["embedding"].shape, (8, 2))
        self.assertEqual(len(events), 4)
        self.assertTrue(all(np.isfinite(row.get("loss", row.get("graph_loss"))) for row in events))
        self.assertIn("decoder_logits_for_BCEWithLogitsLoss", detail["implementation_fixes"])


class BaselineSuiteTests(unittest.TestCase):
    def test_common_population_matches_across_workspaces_and_restores_full_scope(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory(dir=original) as temporary:
            root = Path(temporary); source = root / "raw.xes"; tiny_log(source)
            observed = []
            for name in ("dmchi", "baselines"):
                work = root / name; work.mkdir()
                try:
                    os.chdir(work)
                    with redirect_stdout(io.StringIO()):
                        path = population.prepare_dataset("tiny", source, max_cases=9, population_seed=17)
                    with np.load(path, allow_pickle=True) as stored:
                        observed.append((stored["real_ids"].copy(), stored["reduced"].copy()))
                    with redirect_stdout(io.StringIO()):
                        full = population.prepare_dataset("tiny", source, max_cases=None, population_seed=17)
                    with np.load(full, allow_pickle=True) as stored:
                        self.assertEqual(len(stored["real_ids"]), 18)
                finally:
                    os.chdir(original)
            np.testing.assert_array_equal(observed[0][0], observed[1][0])
            np.testing.assert_array_equal(observed[0][1], observed[1][1])

    def test_four_methods_on_same_original_cases_and_unavailable_mtc_is_not_zero(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory(dir=original) as temporary:
            root = Path(temporary); source = root / "raw.xes"; tiny_log(source)
            cfg = suite.BaselineConfig(n_clusters=2, seeds=(42,), device="cpu",
                dec=DECConfig(hidden_dims=(8, 6), latent_dim=2, pretrain_epochs=1, epochs=1, batch_size=8),
                mtc=MTCConfig(knn=2, hidden_dims_view=(4, 3), hidden_dims_fused=(3, 2), pretrain_epochs=1, epochs=1, memory_gib=.1))
            try:
                os.chdir(root)
                with redirect_stdout(io.StringIO()):
                    inputs = suite.load_inputs("tiny", source, cfg)
                for key in suite.METHODS:
                    with patch.object(suite, "OUT_DIR", root / "results"), redirect_stdout(io.StringIO()):
                        row = inspect.unwrap(suite.run_method)("tiny", key, 42, inputs, cfg)
                    self.assertNotEqual(row["status"], "failed", row)
                    self.assertEqual(row["valid_cases"], 18)
                    with np.load(row["result_path"]) as stored:
                        self.assertEqual(stored["trace_ids"].tolist(), inputs["ids"])
                        self.assertEqual(len(stored["cluster_pred"]), 18)
                    self.assertTrue(Path(row["config_path"]).is_file())
                impossible = replace(cfg, mtc=replace(cfg.mtc, memory_gib=1e-8))
                with patch.object(suite, "OUT_DIR", root / "blocked"), redirect_stdout(io.StringIO()):
                    row = inspect.unwrap(suite.run_method)("tiny", "mtc", 42, inputs, impossible)
                self.assertEqual(row["status"], "resource_exceeded")
                self.assertIsNone(row["silhouette"])
                self.assertIsNone(row["fitness"])
                aggregate = suite.summarize([row], (42,))
                self.assertIsNone(aggregate.iloc[0]["silhouette_mean"])
            finally:
                os.chdir(original)

    def test_summary_requires_every_requested_seed(self):
        base = dict(dataset="tiny", method="DEC", status="complete", silhouette=.4,
                    precision=.5, simplicity=.6, fitness=.7)
        rows = [{**base, "seed": 42}, {**base, "seed": 43}]
        self.assertFalse(suite.summarize(rows, (42, 43, 44)).iloc[0].all_seeds_complete)
        self.assertIsNone(suite.summarize(rows, (42, 43, 44)).iloc[0].silhouette_mean)
        complete = suite.summarize(rows, (42, 43))
        self.assertTrue(complete.iloc[0].all_seeds_complete)
        self.assertEqual(complete.iloc[0].silhouette_std, 0.)


if __name__ == "__main__":
    unittest.main()
