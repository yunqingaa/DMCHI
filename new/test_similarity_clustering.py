from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from similarity_clustering import fuse_similarities, nearest_candidates, cluster_hyper_instances, lift_labels
spec = importlib.util.spec_from_file_location("new_similarity_main", ROOT / "main.py")
pipeline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipeline
spec.loader.exec_module(pipeline)
from test_external_baselines import tiny_log


class SimilarityClusteringTests(unittest.TestCase):
    def test_fusion_and_invalid_views_weights(self):
        a = np.eye(3)
        b = np.ones((3, 3))
        fused, weights = fuse_similarities([a, b, b], (2, 1, 1))
        np.testing.assert_allclose(weights, [.5, .25, .25])
        np.testing.assert_allclose(fused, .5 * a + .5 * b)
        for weights in ((0, 0, 0), (-1, 1, 1), (np.nan, 1, 1)):
            with self.assertRaises(ValueError):
                fuse_similarities([a, b, b], weights)
        asymmetric = b.copy(); asymmetric[0, 1] = .2
        with self.assertRaises(ValueError):
            fuse_similarities([a, asymmetric, b])

    def test_candidate_fallback_deterministic_medoids_and_original_weighted_objective(self):
        similarity = np.full((6, 6), .1)
        np.fill_diagonal(similarity, 1)
        for i in (0, 2, 4):
            similarity[i, i+1] = similarity[i+1, i] = .9
        counts = np.array([2, 3, 4, 5, 6, 7])
        result = cluster_hyper_instances([similarity] * 3, counts, k=2, candidate_k=1, seed=17)
        repeated = cluster_hyper_instances([similarity] * 3, counts, k=2, candidate_k=1, seed=17)
        np.testing.assert_array_equal(result['hyper_labels'], repeated['hyper_labels'])
        self.assertEqual(len(np.unique(result['hyper_labels'])), 2)
        self.assertGreater(result['fallback_mask'].sum(), 0)
        medoids = result['medoid_indices']
        np.testing.assert_array_equal(result['hyper_labels'][medoids], np.arange(2))
        distance = 1 - result['fused_similarity']
        self.assertAlmostEqual(result['objective'], float(counts @ distance[:, medoids].min(axis=1)))
        for i, label in enumerate(result['hyper_labels']):
            self.assertTrue(result['candidate_center_mask'][i, label])
        with self.assertRaises(ValueError):
            cluster_hyper_instances([similarity] * 3, counts, k=7)

    def test_preserves_whole_original_memberships_and_rejects_overlap(self):
        subsets = {'h1': [{'a': 1}, {'b': 1}], 'h2': [{'c': 1}]}
        mapped, membership = lift_labels([1, 0], ['h1', 'h2'], subsets, ['c', 'b', 'a'])
        self.assertEqual(mapped, {'a': 1, 'b': 1, 'c': 0})
        self.assertEqual(membership, {'a': 'h1', 'b': 'h1', 'c': 'h2'})
        with self.assertRaises(ValueError):
            lift_labels([0, 1], ['h1', 'h2'], {'h1': [{'a': 1}], 'h2': [{'a': 1}]}, ['a'])
        with self.assertRaises(ValueError):
            lift_labels([0], ['h1'], subsets, ['a', 'b', 'c'])

    def test_identical_similarities_keep_center_anchors_and_explicit_degeneracy(self):
        result = cluster_hyper_instances([np.ones((5, 5))] * 3, [1] * 5, k=3, candidate_k=1)
        self.assertEqual(len(np.unique(result['hyper_labels'])), 3)
        self.assertTrue(result['all_offdiagonal_distances_zero'])
        self.assertEqual(result['objective'], 0.)


class PipelineTests(unittest.TestCase):
    def test_end_to_end_original_evaluation_and_archival_without_torch_training(self):
        origin = Path.cwd().resolve()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary)
            source = root / 'raw.xes'
            tiny_log(source)
            fake = root / 'source'; fake.mkdir()
            cfg = pipeline.Config(seeds=(17, 18), clusters=2, p_max=3, over_cluster_num=3, candidate_k=1)
            modules = [pipeline, pipeline.hyper, pipeline.graph, pipeline.population]
            with patch.object(pipeline, 'DATASETS', [{'name': 'Dataset1', 'path': str(source)}]), \
                 patch.object(pipeline.management, 'DEFAULT_RUNS_ROOT', root / 'runs'), \
                 patch.object(pipeline.management, 'SOURCE_ROOT', fake), \
                 patch.object(pipeline.management, '_project_modules', return_value=modules), redirect_stdout(io.StringIO()):
                raw, summary = pipeline.run(cfg, ['Dataset1'])
            self.assertTrue((raw.status == 'complete').all(), raw.to_dict('records'))
            self.assertEqual(Path.cwd().resolve(), origin)
            self.assertTrue(summary.all_seeds_complete.iloc[0])
            self.assertTrue(np.isfinite(summary.silhouette_std.iloc[0]))
            run = root / 'runs/run_001'
            folder = run / '_work/result/similarity_dmchi/Dataset1'
            with np.load(folder / 'similarities.npz') as stored:
                ids = stored['trace_ids'].astype(str)
                nodes = stored['node_cluster_ids'].astype(str)
                counts = stored['case_counts']
            for seed in cfg.seeds:
                with np.load(folder / f'seed_{seed}/result.npz') as stored:
                    self.assertEqual(len(stored['original_cluster_pred']), 18)
                    self.assertEqual(stored['case_counts'].sum(), 18)
                    self.assertEqual(len(np.unique(stored['original_cluster_pred'])), 2)
                    np.testing.assert_array_equal(stored['original_cluster_pred'], stored['hyper_labels'][stored['trace_node_index']])
                    np.testing.assert_allclose(stored['normalized_view_weights'], np.asarray(cfg.view_weights)/sum(cfg.view_weights))
                relationships = json.loads((folder / f'seed_{seed}/hyper_instance_relationships.json').read_text(encoding='utf-8'))
                self.assertEqual(sum(len(info['original_trace_ids']) for info in relationships.values()), 18)
                self.assertTrue(all(info['representatives'] for info in relationships.values()))
                for node, count in zip(nodes, counts):
                    self.assertEqual(len(relationships[node]['original_trace_ids']), count)
            self.assertTrue((run / 'source/new/main.py').is_file())
            manifest = json.loads((run / 'source_manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(any(record['path'].replace('\\', '/') == 'source/new/similarity_clustering.py' for record in manifest))
            self.assertTrue((run / 'data_manifest.json').is_file())
            self.assertTrue((folder.parent / 'similarity_summary.csv').is_file())

    def test_csr_compatibility_and_incomplete_summary(self):
        self.assertEqual(pipeline.constraint_rates(np.array([0, 0, 1]), [[0, 1]], [[0, 2]])['csr'], 1.)
        self.assertEqual(pipeline.constraint_rates(np.array([0, 0]), [], [])['csr'], 0.)
        rows = [{'dataset': 'tiny', 'seed': 42, 'status': 'complete',
                 **{key: .5 for key in pipeline.evaluation.CORE_METRICS}}]
        self.assertIsNone(pipeline.summarize(rows, (42, 43)).iloc[0].silhouette_mean)


if __name__ == '__main__':
    unittest.main()
