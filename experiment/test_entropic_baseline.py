from contextlib import redirect_stdout
from dataclasses import replace
import inspect
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from baselines.entropic import fit_entropic
from baselines.entroclus import entropic_clustering_utils as initialization
import external_baselines as suite
from test_external_baselines import tiny_log


class EntropicTests(unittest.TestCase):
    def test_token_membership_frequency_seed_and_reserved_markers(self):
        sequences = [("A-B", "C"), ("A", "B-C"), ("BOS", "EOS"),
                     ("A-B", "C"), ("A", "B-C"), ("start", "end")]
        state = random.getstate()
        labels, details = fit_entropic(sequences, 3, seed=42)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels[0], labels[3])
        self.assertEqual(labels[1], labels[4])
        self.assertEqual(sum(details["cluster_sizes"]), len(sequences))
        self.assertEqual(details["unique_variants"], 4)
        again, _ = fit_entropic(sequences, 3, seed=42)
        np.testing.assert_array_equal(labels, again)
        reverse, _ = fit_entropic(sequences[::-1], 3, seed=42)
        np.testing.assert_array_equal(labels, reverse[::-1])

    def test_invalid_k_and_zero_initialization_weights(self):
        for sequences, k in [([("A",)] * 4, 2), ([("A",), ()], 2)]:
            with self.assertRaises(ValueError):
                fit_entropic(sequences, k)
        self.assertIn(initialization.sample_seed_distance_based({("A",): 0., ("B",): 0.}),
                      [("A",), ("B",)])
        labels, _ = fit_entropic([("A",), ("B",), ("C",)], 3)
        self.assertEqual(len(set(labels)), 3)

    def test_rejects_missing_or_duplicate_variant_assignments(self):
        with patch('baselines.entropic.cluster', return_value=[{('activity_0',): 1}, {}]):
            with self.assertRaises(ValueError):
                fit_entropic([('A',), ('B',)], 2)

    def test_common_original_population_and_real_quality_evaluation(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp); raw = root / 'tiny.xes'; tiny_log(raw)
            cfg = replace(suite.BaselineConfig(), n_clusters=3, seeds=(42,), methods=('entropic',))
            with redirect_stdout(io.StringIO()):
                # Preparation paths in getdata are relative to the current directory.
                origin = Path.cwd()
                try:
                    os.chdir(root)
                    inputs = suite.load_inputs('tiny', str(raw), cfg)
                    with patch.object(suite, 'OUT_DIR', root / 'results'):
                        row = inspect.unwrap(suite.run_method)('tiny', 'entropic', 42, inputs, cfg)
                finally:
                    os.chdir(origin)
            self.assertEqual(row['status'], 'complete', row)
            self.assertEqual(row['realized_clusters'], 3)
            with np.load(row['result_path']) as stored:
                self.assertEqual(stored['trace_ids'].tolist(), inputs['ids'])
                self.assertEqual(stored['cluster_pred'].shape, (18,))
            config = json.loads(Path(row['config_path']).read_text(encoding='utf-8'))
            self.assertEqual(config['entropic']['opt'], 'trace')
            self.assertIn('entropic_source', config)
            for metric in suite.evaluation.CORE_METRICS:
                self.assertTrue(np.isfinite(row[metric]))
            self.assertIn('entropic', suite.DEFAULT_METHODS)


if __name__ == '__main__':
    unittest.main()
