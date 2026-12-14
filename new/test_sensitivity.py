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
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sensitivity as study
from selection_audit import prepare_candidate_tables,close_candidate_tables,select_with_audit,histogram_summary
from similarity_clustering import cluster_hyper_instances
from test_external_baselines import tiny_log


class SensitivityDefinitionTests(unittest.TestCase):
    def test_real_BPI2012_identity_valid_count_and_wrong_year_rejection(self):
        data=study.pipeline.PROJECT_DIR/'data'
        result=study.verify_bpi2012(data/'BPI_Challenge_2012.xes')
        self.assertEqual(result['dataset'],'BPI Challenge 2012')
        self.assertEqual(result['dataset_id'],'Dataset1')
        self.assertEqual(result['raw_cases'],13087)
        self.assertEqual(result['raw_events'],262200)
        self.assertEqual(result['valid_cases'],13087)
        self.assertEqual(study.RAW_LOG_PATH.resolve(),(data/'BPI_Challenge_2012.xes').resolve())
        with self.assertRaisesRegex(ValueError,'identity mismatch'):
            study.verify_bpi2012(data/'BPI_Challenge_2013.xes')

    def test_exact_grids_and_candidate_center_semantics(self):
        self.assertEqual(study.pipeline.Config().assignment_mode,'centers_topk')
        self.assertEqual(study.pipeline.Config().view_weights,(.8,.1,.1))
        plan=study.configurations(study.SensitivityConfig())
        self.assertEqual(len(plan),24)
        self.assertEqual(sum(group=='weights' for group,_,_,_,_ in plan),6)
        self.assertEqual(sum(group=='weight_control' for group,_,_,_,_ in plan),1)
        self.assertEqual([kc for group,_,_,_,kc in plan if group=='candidates'],[1,3,5,10,20,'All'])
        self.assertEqual([cfg.p_max for group,_,_,cfg,_ in plan if group=='pmax'],[1,2,3,5])
        self.assertEqual([cfg.min_ld for group,_,_,cfg,_ in plan if group=='lower'],[1,2,3])
        self.assertEqual([cfg.max_ld for group,_,_,cfg,_ in plan if group=='upper'],[20,30,50,75])
        self.assertTrue(all(cfg.assignment_mode in ('centers_topk','all') for _,_,_,cfg,_ in plan))

    def test_top_final_centers_always_include_best_and_clip_to_K(self):
        rng=np.random.default_rng(12)
        matrix=rng.integers(0,8,(12,12))/7;matrix=(matrix+matrix.T)/2;np.fill_diagonal(matrix,1)
        direct=cluster_hyper_instances([matrix]*3,[1]*12,k=5,assignment_mode='all',seed=17)
        for kc in (1,3,5,10,20):
            out=cluster_hyper_instances([matrix]*3,[1]*12,k=5,assignment_mode='centers_topk',candidate_k=kc,seed=17)
            self.assertEqual(out['candidate_indices'].shape,(12,min(kc,5)))
            self.assertEqual(out['effective_candidate_centers'],min(kc,5))
            self.assertTrue(set(out['candidate_indices'].ravel())<=set(out['medoid_indices']))
            np.testing.assert_array_equal(out['hyper_labels'],direct['hyper_labels'])
            self.assertEqual(out['fallback_mask'].sum(),0)
            self.assertEqual(out['candidate_ranking_similarity_lookups'],12*5)

    def test_audited_selection_matches_original_and_histograms_count_local_pairs(self):
        seq={'a':('A',),'a2':('A',),'b':('B',),'c':('C',)*3,'d':('D',)*5}
        freq={'a':10,'a2':10,'b':9,'c':8,'d':7}
        data={'h':[{tid:99999} for tid in seq]}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            tables,hist=prepare_candidate_tables(data,seq,freq,root)
            try:
                self.assertEqual(sum(hist['unique_variant_pairs'].values()),6)
                self.assertEqual(sum(hist['original_trace_pairs'].values()),10)
                self.assertEqual(hist['original_trace_pairs'][0],1)
                for p in (1,2,3,5):
                    for lower,upper in ((0,50),(1,4),(2,3),(3,20)):
                        selected,_,audit=select_with_audit(tables,p,lower,upper)
                        expected=study.pipeline.hyper.select_multi_centroids(data,p,lower,upper,seq,freq)
                        self.assertEqual(selected,expected)
                        self.assertEqual(audit['hyper_instances'],1)
                selected,_,audit=select_with_audit(tables,5,1,4)
                self.assertEqual([tid for tid,_ in selected['h']],['a','c'])
                self.assertEqual(audit['lower_rejected_candidates'],1)
                self.assertEqual(audit['upper_rejected_candidates'],1)
                _,_,capped=select_with_audit(tables,1,1,4)
                self.assertEqual(capped['distance_checked_candidates'],0)
                self.assertEqual(capped['capacity_not_examined_candidates'],3)
            finally:close_candidate_tables(tables)
        self.assertEqual(histogram_summary({0:2,3:2})['median'],0)

    def test_threshold_screening_preserves_reference_and_skips_inactive_alternatives(self):
        config=study.SensitivityConfig()
        audit={'upper_rejected_candidates':0,'upper_rejection_rate':0.,'lower_rejected_candidates':1,'lower_rejection_rate':.001}
        self.assertTrue(study.threshold_screen('upper',replace(config.base,max_ld=75),audit,config)['skip'])
        self.assertFalse(study.threshold_screen('upper',config.base,audit,config)['skip'])
        self.assertFalse(study.threshold_screen('upper',replace(config.base,max_ld=75),audit,replace(config,run_inactive_thresholds=True))['skip'])
        self.assertTrue(study.threshold_screen('lower',replace(config.base,min_ld=1),audit,replace(config,min_trigger_rate=.01))['skip'])


class SensitivityExecutionTests(unittest.TestCase):
    def test_inactive_thresholds_write_skipped_seed_records_not_zero_metrics(self):
        origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,'source_path':str(raw),
                'source_sha256':study.pipeline.evaluation._hash(raw),'test_fixture':True}
            config=study.SensitivityConfig(base=study.pipeline.Config(seeds=(42,43,44,45,46),clusters=2,p_max=3,min_ld=0,over_cluster_num=3),groups=('lower',))
            modules=[study,study.pipeline,study.pipeline.hyper,study.pipeline.graph,study.pipeline.population]
            with patch.object(study,'verify_bpi2012',return_value=identity), \
                 patch.object(study.pipeline.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(study.pipeline.management,'SOURCE_ROOT',fake), \
                 patch.object(study.pipeline.management,'_project_modules',return_value=modules), \
                 patch.object(study.pipeline,'run_seed',side_effect=AssertionError('Inactive thresholds must not repeat clustering')),redirect_stdout(io.StringIO()):
                results,summary=study.run(config,raw)
            self.assertEqual(len(results),15)
            self.assertTrue((results.status=='skipped_inactive_threshold').all())
            self.assertTrue(results.silhouette.isna().all())
            self.assertTrue(summary.silhouette_mean.isna().all())
            self.assertTrue((summary.full_coverage_seeds==0).all())

    def test_candidate_sweep_fixed_centers_same_full_original_labels(self):
        origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,'source_path':str(raw),
                'source_sha256':study.pipeline.evaluation._hash(raw),'test_fixture':True}
            config=study.SensitivityConfig(base=study.pipeline.Config(seeds=(17,),clusters=2,p_max=3,min_ld=0,over_cluster_num=3),groups=('candidates',))
            modules=[study,study.pipeline,study.pipeline.hyper,study.pipeline.graph,study.pipeline.population]
            with patch.object(study,'verify_bpi2012',return_value=identity), \
                 patch.object(study.pipeline.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(study.pipeline.management,'SOURCE_ROOT',fake), \
                 patch.object(study.pipeline.management,'_project_modules',return_value=modules),redirect_stdout(io.StringIO()):
                raw_results,summary=study.run(config,raw)
            self.assertEqual(len(raw_results),6)
            self.assertEqual(set(raw_results.dataset),{'BPI Challenge 2012'})
            self.assertEqual(set(raw_results.dataset_id),{'Dataset1'})
            self.assertTrue((raw_results.status=='complete').all(),raw_results.to_dict('records'))
            self.assertEqual(raw_results.similarity_sha256.nunique(),1)
            self.assertTrue((raw_results.original_trace_retention_ratio==1).all())
            comparisons=study.candidate_comparisons(raw_results.to_dict('records'))
            self.assertTrue(comparisons.labels_identical.all())
            self.assertTrue((raw_results.fallback_count==0).all())
            self.assertEqual(raw_results[raw_results.variant=='KC_20'].effective_candidate_centers.iloc[0],2)
            out=root/'runs/run_001/_work/result/bpi2012_sensitivity'
            self.assertTrue((out/'shared/edit_distance_distribution.json').is_file())
            self.assertTrue((out/'candidate_label_comparisons.npz').is_file())
            self.assertTrue((out/'sensitivity_summary.csv').is_file())

    def test_audit_only_no_PAM_or_quality_evaluation(self):
        origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,'source_path':str(raw),
                'source_sha256':study.pipeline.evaluation._hash(raw),'test_fixture':True}
            config=study.SensitivityConfig(base=study.pipeline.Config(seeds=(17,),clusters=2,p_max=3,min_ld=0,over_cluster_num=2),groups=('lower','upper'),audit_only=True)
            modules=[study,study.pipeline,study.pipeline.hyper,study.pipeline.graph,study.pipeline.population]
            with patch.object(study,'verify_bpi2012',return_value=identity), \
                 patch.object(study.pipeline.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(study.pipeline.management,'SOURCE_ROOT',fake), \
                 patch.object(study.pipeline.management,'_project_modules',return_value=modules), \
                 patch.object(study.pipeline,'run_seed',side_effect=AssertionError('Audit must not cluster/evaluate')),redirect_stdout(io.StringIO()):
                result=study.run(config,raw)
            self.assertTrue(result['audit_only'])
            self.assertTrue((Path(result['output_path'])/'threshold_screening.csv').is_file())
            self.assertFalse((Path(result['output_path'])/'sensitivity_raw.csv').exists())


if __name__=='__main__':unittest.main()
