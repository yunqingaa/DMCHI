from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation as study
from dataset_identity import inspect_xes, verify_bpi2012, BPI2012_NAME
from similarity_clustering import cluster_hyper_instances
from test_external_baselines import tiny_log


class FormalDefinitionTests(unittest.TestCase):
    def test_center_ranking_diagnostics_preserve_ties_as_undefined_correlation(self):
        from view_diagnostics import write_run_diagnostics
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root=Path(temporary)
            matrix=np.eye(3);constant=np.ones((3,3));fused=.9*matrix+.1*constant
            source=root/'result.npz'
            np.savez(source,control_flow_similarity=matrix,organizational_similarity=constant,
                performance_similarity=constant,fused_similarity=fused,medoid_indices=[0,2],node_cluster_ids=['a','b','c'])
            write_run_diagnostics(source,root/'diagnostics',study.pipeline.save_tables)
            rows=json.loads((root/'diagnostics/center_ranking_changes.json').read_text(encoding='utf-8'))
            self.assertTrue(all(row['center_rank_kendall_tau'] is None for row in rows if row['view']=='PER'))
            with np.load(root/'diagnostics/center_rankings.npz') as stored:
                self.assertEqual(stored['center_hyper_ids'].tolist(),['a','c'])
                self.assertEqual(stored['PER_scores'].shape,(3,2))

    def test_exact_A_to_E_configurations(self):
        plan = study.configurations(study.AblationConfig())
        self.assertEqual(len(plan), 17)
        by_id = {tag: (rep, cfg) for _, tag, _, rep, cfg in plan}
        self.assertEqual(by_id['A1'][0], 'single')
        self.assertEqual(by_id['A2'][0], 'multi')
        for key, weights in {'B1':(1,0,0), 'B2':(.8,.2,0), 'B3':(.8,0,.2), 'B4':(1/3,)*3, 'B5':(.8,.1,.1)}.items():
            np.testing.assert_allclose(by_id[key][1].view_weights, weights)
        self.assertEqual(by_id['C3'][1].candidate_k, 10)
        self.assertEqual(by_id['E3'][1].assignment_mode, 'neighbors_no_fallback')
        self.assertTrue(all(cfg.clusters == 5 and cfg.seeds == (42,43,44,45,46) for _,_,_,_,cfg in plan))

    def test_real_local_BPI2012_and_BPI2013_contents_not_just_filenames(self):
        data = study.pipeline.PROJECT_DIR / 'data'
        good = verify_bpi2012(data / 'BPI_Challenge_2012.xes')
        self.assertEqual(good['dataset'], BPI2012_NAME)
        self.assertEqual(good['raw_cases'], 13087)
        self.assertEqual(good['raw_events'], 262200)
        self.assertEqual(good['valid_cases'], 13087)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            verify_bpi2012(data / 'BPI_Challenge_2013.xes')

    def test_no_fallback_keeps_unknowns_and_does_not_claim_full_objective(self):
        matrix = np.full((6, 6), .1); np.fill_diagonal(matrix, 1)
        for i in (0,2,4):
            matrix[i,i+1] = matrix[i+1,i] = .9
        result = cluster_hyper_instances([matrix]*3, [3]*6, k=2, candidate_k=1, assignment_mode='neighbors_no_fallback')
        self.assertGreater(result['unassigned_mask'].sum(), 0)
        self.assertEqual(result['fallback_mask'].sum(), 0)
        self.assertIsNone(result['objective'])
        self.assertGreater(result['fallback_needed_mask'].sum(), 0)


class FormalExecutionTests(unittest.TestCase):
    def test_all_17_variants_fixed_partition_shared_scaling_named_results(self):
        origin = Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary); raw=root/'synthetic.xes'; tiny_log(raw)
            fake=root/'source'; fake.mkdir()
            identity={'dataset':BPI2012_NAME, 'dataset_id':'Dataset1', 'identity_verified':True,
                'source_path':str(raw), 'source_sha256':study.pipeline.evaluation._hash(raw), 'test_fixture':True}
            cfg=study.AblationConfig(base=study.pipeline.Config(seeds=(17,), clusters=2, p_max=3, min_ld=0, over_cluster_num=2))
            modules=[study, study.pipeline, study.pipeline.hyper, study.pipeline.graph, study.pipeline.population]
            with patch.object(study, 'verify_bpi2012', return_value=identity), \
                 patch.object(study.pipeline.management, 'DEFAULT_RUNS_ROOT', root/'runs'), \
                 patch.object(study.pipeline.management, 'SOURCE_ROOT', fake), \
                 patch.object(study.pipeline.management, '_project_modules', return_value=modules), redirect_stdout(io.StringIO()):
                rows, summary=study.run(cfg, raw)
            self.assertEqual(len(rows),17)
            self.assertEqual(set(rows.dataset), {BPI2012_NAME})
            self.assertFalse((rows.status=='failed').any(), rows.to_dict('records'))
            self.assertTrue((rows.run_scope=='preexperiment').all())
            out=root/'runs/run_001/_work/result/bpi2012_ablation'
            with np.load(out/'shared/single/similarities.npz') as a, np.load(out/'shared/multi/similarities.npz') as b:
                for key in ('node_cluster_ids','trace_ids','trace_node_index','case_counts'):
                    np.testing.assert_array_equal(a[key],b[key])
                self.assertEqual(a['vocab_sha256'].item(),b['vocab_sha256'].item())
                reps_a=json.loads(a['representative_counts_json'].item()); reps_b=json.loads(b['representative_counts_json'].item())
                self.assertTrue(all(v==1 for v in reps_a.values()))
                self.assertGreater(sum(reps_b.values()),sum(reps_a.values()))
            self.assertTrue((out/'view_diagnostics/view_distributions.npz').is_file())
            self.assertTrue((out/'view_diagnostics/view_correlations.csv').is_file())
            self.assertEqual(len(list((out/'BPI_Challenge_2012/B').glob('*/seed_17/view_diagnostics/center_rankings.npz'))),5)
            paired=study.paired_assignments(rows.to_dict('records'))
            self.assertTrue(paired[paired.variant.isin(['C2','C3','E2'])].original_labels_identical.all())
            self.assertFalse(summary[summary.variant=='E3'].publication_eligible.iloc[0])
            for path in (out/'BPI_Challenge_2012').glob('*/*/seed_17/evaluation/config.json'):
                metadata=json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(metadata['dataset'], BPI2012_NAME)
                self.assertEqual(metadata['dataset_id'], 'Dataset1')

    def test_incomplete_E3_saves_all_members_and_skips_biased_metrics(self):
        origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary); raw=root/'raw.xes'; tiny_log(raw)
            product=root/'product'; product.mkdir()
            ids=np.asarray([f'case_{i:03d}' for i in range(18)])
            subsets={str(i):[{str(tid):1} for tid in ids[i*3:i*3+3]] for i in range(6)}
            representatives={key:[[next(iter(items[0])),1]] for key,items in subsets.items()}
            study.pipeline.save_json(product/'clusters_variants_Dataset1.json',subsets)
            study.pipeline.save_json(product/'centroids_result_Dataset1.json',representatives)
            matrix=np.full((6,6),.1);np.fill_diagonal(matrix,1)
            for i in (0,2,4):matrix[i,i+1]=matrix[i+1,i]=.9
            source=root/'similarities.npz'
            np.savez(source,control_flow_similarity=matrix,organizational_similarity=matrix,performance_similarity=matrix,
                node_cluster_ids=np.array(list(subsets)),trace_ids=ids,trace_node_index=np.arange(18)//3,
                case_counts=[3]*6,must_link_pairs=np.empty((0,2),dtype=int),cannot_link_pairs=np.empty((0,2),dtype=int),vocab_sha256='fixture')
            cfg=study.pipeline.Config(clusters=2,candidate_k=1,assignment_mode='neighbors_no_fallback')
            try:
                os.chdir(root)
                with redirect_stdout(io.StringIO()), patch.object(study.pipeline.evaluation,'evaluate_original_traces',side_effect=AssertionError('Do not evaluate a subset')):
                    row=study.pipeline.run_seed('Dataset1',42,cfg,str(raw),source,result_dir=root/'result',
                        experiment_context={'dataset':BPI2012_NAME})
            finally:os.chdir(origin)
            self.assertEqual(row['status'],'diagnostic_unassigned')
            self.assertGreater(row['unassigned_original_traces'],0)
            self.assertEqual(row['fallback_count'],0)
            self.assertIsNone(row['silhouette'])
            with np.load(root/'result/result.npz') as saved:
                self.assertEqual(len(saved['original_cluster_pred']),18)
                self.assertTrue(np.any(saved['original_cluster_pred']<0))
                self.assertTrue(np.isnan(saved['fitness']))
            self.assertTrue((root/'result/evaluation_skipped.json').is_file())


if __name__=='__main__':unittest.main()
