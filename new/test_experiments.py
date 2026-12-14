from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as suite
from similarity_clustering import cluster_hyper_instances, CENTER_METHODS
from test_external_baselines import tiny_log


class ExperimentalPolicyTests(unittest.TestCase):
    def test_weight_grid_reference_equal_and_simplex(self):
        default = suite.weight_grid()
        self.assertEqual(len(default), 13)
        self.assertIn(suite.REFERENCE_WEIGHTS, default)
        self.assertTrue(any(np.allclose(weights, [.8, .1, .1]) for weights in default))
        self.assertTrue(any(np.allclose(weights, [1/3]*3) for weights in default))
        self.assertTrue(all(np.isclose(sum(weights), 1) and min(weights) >= 0 for weights in default))
        self.assertEqual(len(suite.weight_grid(simplex_step=.1)), 67)
        self.assertEqual(len(suite.weight_grid(custom=[(.8, .1, .1), (8., 1., 1.)])), 2)
        with self.assertRaises(ValueError):
            suite.weight_grid(simplex_step=.3)
        pending = suite.reference_comparisons([dict(dataset='tiny', study='weights', variant='first',
            seed=42, status='complete', weight_cf=0., weight_org=.5, weight_per=.5,
            **{key: .5 for key in suite.pipeline.evaluation.CORE_METRICS})])
        self.assertEqual(pending.iloc[0]['status'], 'unavailable')
        self.assertIsNone(suite.metric_delta({'silhouette': None}, {'silhouette': None}, 'silhouette'))

    def test_center_methods_only_change_centers_and_use_same_assignment(self):
        rng = np.random.default_rng(8)
        a = rng.uniform(0, 1, (8, 8)); a = (a + a.T)/2; np.fill_diagonal(a, 1)
        counts = np.array([3, 20, 1, 8, 4, 7, 9, 5])
        for method in CENTER_METHODS:
            out = cluster_hyper_instances([a]*3, counts, k=3, candidate_k=2, seed=17, center_method=method)
            repeat = cluster_hyper_instances([a]*3, counts, k=3, candidate_k=2, seed=17, center_method=method)
            np.testing.assert_array_equal(out['medoid_indices'], repeat['medoid_indices'])
            self.assertEqual(len(np.unique(out['hyper_labels'])), 3)
            self.assertEqual(out['assignment_mode'], 'neighbors')
            if method == 'frequency':
                np.testing.assert_array_equal(out['medoid_indices'], [1, 3, 6])

    def test_paired_comparison_checks_weights_and_original_membership(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            direct, filtered = root / 'direct.npz', root / 'filtered.npz'
            arrays = dict(similarity_sha256='hash', medoid_indices=[0, 1], trace_ids=['a', 'b'],
                node_cluster_ids=['0', '1'], trace_node_index=[0, 1], case_counts=[1, 1],
                normalized_view_weights=[.8, .1, .1], fused_similarity=np.eye(2),
                original_cluster_pred=[0, 1], hyper_labels=[0, 1])
            np.savez(direct, **arrays)
            base = dict(dataset='tiny', seed=42, study='assignment', status='complete', fallback_rate=0.,
                clustering_seconds=.1, assignment_seconds=.01,
                **{key: .5 for key in suite.pipeline.evaluation.CORE_METRICS})
            rows = [{**base, 'variant': 'all_centers', 'result_path': str(direct)},
                    {**base, 'variant': 'neighbors_k1', 'result_path': str(filtered)}]
            np.savez(filtered, **arrays)
            self.assertTrue(suite.assignment_comparisons(rows).iloc[0].original_labels_identical)
            np.savez(filtered, **{**arrays, 'trace_node_index': [1, 0]})
            with self.assertRaises(ValueError):
                suite.assignment_comparisons(rows)
            np.savez(filtered, **{**arrays, 'normalized_view_weights': [1/3]*3})
            with self.assertRaises(ValueError):
                suite.assignment_comparisons(rows)

    def test_candidate_and_direct_assignments_equivalent_even_with_ties(self):
        rng = np.random.default_rng(14)
        for size in (5, 8, 12):
            a = rng.integers(0, 4, (size, size))/3
            a = np.maximum(a, a.T); np.fill_diagonal(a, 1)
            for method in CENTER_METHODS:
                direct = cluster_hyper_instances([a]*3, [1]*size, k=3, seed=19,
                                                  center_method=method, assignment_mode='all')
                self.assertFalse(direct['fallback_mask'].any())
                self.assertEqual(direct['candidate_indices'].shape, (size, 0))
                for kn in (1, 2, size):
                    candidates = cluster_hyper_instances([a]*3, [1]*size, k=3, seed=19,
                        center_method=method, candidate_k=kn, assignment_mode='neighbors')
                    np.testing.assert_array_equal(direct['medoid_indices'], candidates['medoid_indices'])
                    np.testing.assert_array_equal(direct['hyper_labels'], candidates['hyper_labels'])


class ExperimentRunnerTests(unittest.TestCase):
    def test_three_studies_share_inputs_and_save_paired_original_evaluations(self):
        origin = Path.cwd().resolve()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary)
            source = root / 'raw.xes'; tiny_log(source)
            fake_source = root / 'source'; fake_source.mkdir()
            cfg = suite.ExperimentConfig(
                base=suite.pipeline.Config(seeds=(17, 18), clusters=2, p_max=3, over_cluster_num=3, candidate_k=1),
                weight_grid=((.8, .1, .1),), candidate_ks=(1, 3))
            modules = [suite, suite.pipeline, suite.pipeline.hyper, suite.pipeline.graph, suite.pipeline.population]
            with patch.object(suite, 'DATASETS', [{'name': 'Dataset1', 'path': str(source)}]), \
                 patch.object(suite.pipeline.management, 'DEFAULT_RUNS_ROOT', root / 'runs'), \
                 patch.object(suite.pipeline.management, 'SOURCE_ROOT', fake_source), \
                 patch.object(suite.pipeline.management, '_project_modules', return_value=modules), redirect_stdout(io.StringIO()):
                raw, summary = suite.run(cfg, ['Dataset1'])
            self.assertEqual(len(raw), 18)  # 2 weights + 4 centers + 3 assignment policies; two seeds.
            self.assertTrue((raw.status == 'complete').all(), raw.to_dict('records'))
            self.assertEqual(raw.similarity_sha256.nunique(), 1)
            self.assertEqual(raw.vocab_sha256.nunique(), 1)
            self.assertTrue(summary.all_seeds_complete.all())
            run = root / 'runs/run_001'
            folder = run / '_work/result/similarity_experiments'
            paired = suite.assignment_comparisons(raw.to_dict('records'))
            self.assertEqual(len(paired), 4)
            self.assertTrue((paired.status == 'complete').all())
            self.assertTrue(paired.original_labels_identical.all())
            self.assertTrue((paired.original_ari == 1).all())
            self.assertTrue((paired.changed_original_traces == 0).all())
            self.assertTrue((paired.silhouette_delta == 0).all())
            for study in suite.STUDIES:
                self.assertTrue((folder / study / 'summary.csv').is_file())
            self.assertTrue((folder / 'assignment/paired_comparisons.npz').is_file())
            self.assertTrue((folder / 'weights/reference_comparisons.json').is_file())
            self.assertTrue((run / 'source/new/experiments.py').is_file())
            with np.load(folder / 'shared/Dataset1/similarities.npz') as inputs:
                self.assertEqual(inputs['case_counts'].sum(), 18)
            for path in folder.glob('Dataset1/*/*/seed_17/result.npz'):
                with np.load(path) as result:
                    self.assertEqual(len(result['original_cluster_pred']), 18)
                    np.testing.assert_array_equal(result['original_cluster_pred'], result['hyper_labels'][result['trace_node_index']])
                    metadata = json.loads(result['config_json'].item())
                    self.assertIn(metadata['experiment_context']['study'], suite.STUDIES)


if __name__ == '__main__':
    unittest.main()
