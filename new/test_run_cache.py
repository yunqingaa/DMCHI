from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_cache
import sensitivity
import evaluation_compat
from test_external_baselines import tiny_log


class CacheTests(unittest.TestCase):
    def test_clustering_reuse_force_measure_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root=Path(temporary); cache=root/'_work/_dedup'; calls=[]
            def compute():
                calls.append(1)
                return {'hyper_labels':np.array([0,1]),'history':[{'objective':0.}], 'converged':True}
            first,meta=run_cache.clustering(cache,'key',compute,root/'first')
            second,reused=run_cache.clustering(cache,'key',compute,root/'second')
            self.assertEqual(len(calls),1)
            self.assertTrue(reused['clustering_reused'])
            self.assertIsNone(reused['clustering_seconds'])
            np.testing.assert_array_equal(first['hyper_labels'],second['hyper_labels'])
            run_cache.clustering(cache,'key',compute,root/'benchmark',force_measure=True)
            self.assertEqual(len(calls),2)
            (cache/'clustering/key/outcome.npz').write_bytes(b'corrupt')
            _,recomputed=run_cache.clustering(cache,'key',compute,root/'after_corruption')
            self.assertEqual(len(calls),3)
            self.assertFalse(recomputed['clustering_reused'])

    def test_evaluation_reuse_updates_seed_metadata_and_never_caches_partial(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root=Path(temporary);cache=root/'_work/_dedup';calls=[]
            def compute(folder,status='complete'):
                calls.append(1);folder.mkdir(parents=True)
                result={'evaluation_status':status,'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','seed':42,
                        'evaluation_dir':str(folder),**{name:.5 for name in run_cache.evaluation.CORE_METRICS}}
                for name in ('config.json','metrics.json'):
                    run_cache.management._json(folder/name,result)
                (folder/'metrics.csv').write_text('dataset,seed,precision\nDataset1,42,0.50000000000000001\n',encoding='utf-8')
                np.savez(folder/'metrics.npz',**result)
                (folder/'cluster_0.pnml').write_text('<pnml/>')
                return result
            a=root/'first';b=root/'second'
            run_cache.evaluate(cache,'key',lambda:compute(a),a,dict(dataset='BPI Challenge 2012',dataset_id='Dataset1',method='test',seed=42))
            result,info=run_cache.evaluate(cache,'key',lambda:compute(b),b,dict(dataset='BPI Challenge 2012',dataset_id='Dataset1',method='test',seed=43))
            self.assertEqual(len(calls),1)
            self.assertTrue(info['evaluation_reused'])
            self.assertIsNone(info['evaluation_seconds'])
            self.assertEqual(result['seed'],43)
            self.assertTrue((b/'cluster_0.pnml').is_file())
            metadata=json.loads((b/'config.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['seed'],43)
            self.assertEqual(metadata['evaluation_source_seed'],42)
            self.assertIn('0.50000000000000001',(b/'metrics.csv').read_text(encoding='utf-8'))
            for i in range(2):
                folder=root/f'partial_{i}'
                run_cache.evaluate(cache,'partial',lambda folder=folder:compute(folder,'partial'),folder,dict(seed=42))
            self.assertEqual(len(calls),3)

    def test_evaluation_key_changes_with_labels_protocol_features_and_raw_data(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root=Path(temporary);raw=root/'raw';features=root/'features'
            raw.write_text('a');features.write_text('features')
            def key(labels):
                return run_cache.evaluation_key('Dataset1',labels,raw,features,{},evaluation_compat.__file__)
            original=key({'a':0,'b':1})
            self.assertEqual(original,key({'b':1,'a':0}))
            self.assertNotEqual(original,key({'a':1,'b':1}))
            with patch.object(run_cache.evaluation,'PROTOCOL',replace(run_cache.evaluation.PROTOCOL,sample_seed=99)):
                self.assertNotEqual(original,key({'a':0,'b':1}))
            features.write_text('changed features');self.assertNotEqual(original,key({'a':0,'b':1}))
            before=key({'a':0,'b':1});raw.write_text('changed raw');self.assertNotEqual(before,key({'a':0,'b':1}))


class CacheIntegrationTests(unittest.TestCase):
    def test_dedup_and_uncached_outputs_match_with_candidate_timings_fresh(self):
        p=sensitivity.pipeline;origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,
                      'source_path':str(raw),'source_sha256':p.evaluation._hash(raw),'test_fixture':True}
            base=p.Config(seeds=(17,),clusters=2,p_max=3,min_ld=0,over_cluster_num=3)
            cfg=sensitivity.SensitivityConfig(base=base,groups=('candidates',))
            modules=[sensitivity,p,p.hyper,p.graph,p.population]
            with patch.object(sensitivity,'verify_bpi2012',return_value=identity), \
                 patch.object(p.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(p.management,'SOURCE_ROOT',fake), \
                 patch.object(p.management,'_project_modules',return_value=modules),redirect_stdout(io.StringIO()):
                cached,_=sensitivity.run(cfg,raw)
                uncached,_=sensitivity.run(replace(cfg,base=replace(base,deduplicate=False)),raw)
            self.assertTrue((cached.status=='complete').all(),cached.to_dict('records'))
            self.assertTrue((uncached.status=='complete').all())
            self.assertFalse(cached.clustering_reused.any())  # Candidate benchmarks keep real timings.
            self.assertTrue(cached.clustering_timing_measured.all())
            self.assertEqual(cached.evaluation_reused.sum(),5)
            self.assertFalse(uncached.evaluation_reused.any())
            for name in p.evaluation.CORE_METRICS:
                np.testing.assert_allclose(cached[name],uncached[name])
            for a,b in zip(cached.result_path,uncached.result_path):
                with np.load(a) as ca,np.load(b) as cb:
                    np.testing.assert_array_equal(ca['original_cluster_pred'],cb['original_cluster_pred'])
            report=json.loads((root/'runs/run_001/deduplication_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(report['clustering_computations'],6)
            self.assertEqual(report['evaluation_computations'],1)
            self.assertEqual(report['evaluation_reuses'],5)
            self.assertTrue((root/'runs/run_001/deduplication_summary.npz').is_file())
            self.assertFalse((root/'runs/run_002/_work/_dedup').exists())


if __name__=='__main__':unittest.main()
