from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation_compat as adapter
import sensitivity
pipeline = sensitivity.pipeline
from test_external_baselines import tiny_log


class EvaluatorCompatibilityTests(unittest.TestCase):
    def test_real_old_signature_scores_once_and_preserves_display_metadata(self):
        origin = Path.cwd()
        native = adapter.trace_evaluation.evaluate_original_traces
        calls = []
        # Reproduce the deployed evaluator's signature exactly: no dataset_label.
        def legacy(dataset_name, trace_labels, *, method, seed=42, output_dir, raw_path=None):
            calls.append(1)
            return native(dataset_name, trace_labels, method=method, seed=seed,
                          output_dir=output_dir, raw_path=raw_path)
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary); source = root / 'raw.xes'; tiny_log(source)
            try:
                os.chdir(root)
                with redirect_stdout(io.StringIO()):
                    path = pipeline.population.prepare_dataset('Dataset1', source)
                with np.load(path, allow_pickle=True) as stored:
                    ids = stored['real_ids'].astype(str).tolist()
                labels = {tid: index % 2 for index, tid in enumerate(ids)}
                with patch.object(adapter.trace_evaluation, 'evaluate_original_traces', legacy):
                    self.assertFalse(adapter.backend_info()['supports_dataset_label'])
                    result = adapter.evaluate('Dataset1', labels, dataset_label='BPI Challenge 2012', method='test',
                                              seed=42, output_dir=root/'legacy', raw_path=str(source))
                expected = native('Dataset1', labels, dataset_label='BPI Challenge 2012', method='test',
                                  seed=42, output_dir=root/'native', raw_path=str(source))
                self.assertEqual(len(calls), 1)
                for key in pipeline.evaluation.CORE_METRICS:
                    self.assertEqual(result[key], expected[key])
                for name in ('config.json', 'metrics.json'):
                    saved = json.loads((root/'legacy'/name).read_text(encoding='utf-8'))
                    self.assertEqual(saved['dataset'], 'BPI Challenge 2012')
                    self.assertEqual(saved['dataset_id'], 'Dataset1')
                self.assertEqual(pd.read_csv(root/'legacy/metrics.csv').dataset.iloc[0], 'BPI Challenge 2012')
                with np.load(root/'legacy/metrics.npz') as saved:
                    self.assertEqual(saved['dataset'].item(), 'BPI Challenge 2012')
                    self.assertEqual(saved['precision'].item(), expected['precision'])
                self.assertTrue((root/'legacy/evaluation_adapter.json').is_file())
            finally:
                os.chdir(origin)

    def test_native_api_gets_label_without_metadata_fallback(self):
        calls = []
        def native(dataset_name, labels, *, method, seed, output_dir, raw_path, dataset_label=None):
            calls.append(dataset_label)
            return {'dataset': dataset_label, 'fitness': .7}
        with patch.object(adapter.trace_evaluation, 'evaluate_original_traces', native):
            result = adapter.evaluate('Dataset1', {}, dataset_label='BPI Challenge 2012',
                                      method='test', seed=42, output_dir='unused', raw_path='unused')
        self.assertEqual(calls, ['BPI Challenge 2012'])
        self.assertEqual(result['fitness'], .7)

    def test_internal_TypeError_is_never_retried_or_hidden(self):
        calls = []
        def broken(dataset_name, labels, *, method, seed, output_dir, raw_path):
            calls.append(1)
            raise TypeError('genuine scorer failure')
        with patch.object(adapter.trace_evaluation, 'evaluate_original_traces', broken):
            with self.assertRaisesRegex(TypeError, 'genuine scorer failure'):
                adapter.evaluate('Dataset1', {}, dataset_label='BPI Challenge 2012',
                                 method='test', seed=42, output_dir='unused', raw_path='unused')
        self.assertEqual(len(calls), 1)

    def test_failed_sensitivity_summary_is_not_evaluated(self):
        rows = [dict(dataset='BPI Challenge 2012', group='weights', variant='W1', variant_label='W1', representation='ref',
            center_method='pam', assignment_mode='centers_topk', weight_cf=.5, weight_org=.25, weight_per=.25,
            seed=seed, status='failed', diagnostic_only=False, publication_eligible=False, requested_kc='5',
            p_max=5, d_min=2, d_max=50, **{key: None for key in pipeline.evaluation.CORE_METRICS}) for seed in (42,43,44,45,46)]
        result = sensitivity.summarize(rows, (42,43,44,45,46)).iloc[0]
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['full_coverage_seeds'], 0)
        self.assertIsNone(result['silhouette_mean'])


if __name__ == '__main__':
    unittest.main()
