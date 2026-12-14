from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ablation as study
import sensitivity
import resume_support as resume
from test_external_baselines import tiny_log


class ResumeTests(unittest.TestCase):
    def test_install_pipeline_supports_legacy_main_and_is_idempotent(self):
        def seed(ds_name, seed, result_dir=None):
            return ds_name, seed
        legacy = SimpleNamespace(run_seed=seed)
        resume.install_pipeline(legacy)
        checkpoint = legacy.run_seed
        self.assertIs(legacy.resume_support, resume)
        self.assertTrue(checkpoint._resume_checkpoint)
        self.assertEqual(checkpoint('Dataset1', 42), ('Dataset1', 42))
        resume.install_pipeline(legacy)
        self.assertIs(legacy.run_seed, checkpoint)
        self.assertIs(resume.resume_seed(checkpoint), checkpoint)

    def test_interrupted_run_keeps_finished_seeds_and_continues_in_same_directory(self):
        p=study.pipeline;origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            (fake/'trace_evaluation.py').write_text(Path(resume.evaluation.__file__).read_text(encoding='utf-8'),encoding='utf-8')
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,'source_path':str(raw),
                      'source_sha256':p.evaluation._hash(raw),'test_fixture':True}
            cfg=study.AblationConfig(base=p.Config(seeds=(17,18),clusters=2,p_max=3,min_ld=0,over_cluster_num=2),groups=('A',))
            modules=[study,p,p.hyper,p.graph,p.population]
            original=p.run_seed;calls=[]
            def stop(*args,**kwargs):
                if len(calls)==2:
                    folder=Path(kwargs['result_dir']);folder.mkdir(parents=True)
                    (folder/'partial.txt').write_text('interrupted')
                    raise KeyboardInterrupt('synthetic interruption')
                row=original(*args,**kwargs);calls.append(row);return row
            with patch.object(study,'verify_bpi2012',return_value=identity), \
                 patch.object(p.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(p.management,'SOURCE_ROOT',fake), \
                 patch.object(p.management,'_project_modules',return_value=modules),redirect_stdout(io.StringIO()):
                with patch.object(p,'run_seed',side_effect=stop),self.assertRaises(KeyboardInterrupt):
                    study.run(cfg,raw)
                run=root/'runs/run_001';output=run/'_work/result/bpi2012_ablation'
                # Legacy runs predate the infrastructure-only deduplicate flag.
                document=resume.read_json(output/'config.json');document['config']['base'].pop('deduplicate')
                p.save_json(output/'config.json',document)
                for path in output.glob('BPI_Challenge_2012/A/A1/seed_*/config.json'):
                    document=resume.read_json(path);document['parameters'].pop('deduplicate');p.save_json(path,document)
                first=output/'BPI_Challenge_2012/A/A1/seed_17/result.npz'
                first_hash=p.evaluation._hash(first)
                config_bytes=(run/'config.json').read_bytes();source_bytes=(run/'source_manifest.json').read_bytes()
                with patch.object(study,'prepare_inputs',side_effect=AssertionError('Do not reprocess frozen inputs')):
                    rows,summary=resume.resume_cli(run,study.OUT_DIR,study.AblationConfig,p.Config,study.run)
            self.assertEqual(Path.cwd(),origin)
            self.assertEqual(len(rows),4)
            self.assertTrue((rows.status=='complete').all(),rows.to_dict('records'))
            self.assertEqual(p.evaluation._hash(first),first_hash)
            self.assertEqual((run/'config.json').read_bytes(),config_bytes)
            self.assertEqual((run/'source_manifest.json').read_bytes(),source_bytes)
            self.assertFalse((root/'runs/run_002').exists())
            attempts=list((run/'resume_history').glob('*/progress.json'))
            self.assertEqual(len(attempts),1)
            progress=resume.read_json(attempts[0])
            self.assertEqual(progress['skipped'],2)
            self.assertEqual(progress['rerun'],2)
            self.assertTrue(any(Path(item['archived']).joinpath('partial.txt').is_file() for item in progress['archives']))
            self.assertTrue((summary.full_coverage_seeds==2).all())
            with patch.object(resume,'owner_alive',return_value=True),self.assertRaisesRegex(RuntimeError,'still running'):
                with resume.resume_run(run,study.OUT_DIR,cfg):pass
            with self.assertRaisesRegex(ValueError,'cannot change'):
                with resume.resume_run(run,study.OUT_DIR,replace(cfg,base=replace(cfg.base,p_max=9))):pass

    def test_sensitivity_loads_saved_selections_instead_of_repeating_distance_audit(self):
        p=sensitivity.pipeline;origin=Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root=Path(temporary);raw=root/'raw.xes';tiny_log(raw)
            fake=root/'source';fake.mkdir()
            identity={'dataset':'BPI Challenge 2012','dataset_id':'Dataset1','identity_verified':True,'source_path':str(raw),
                      'source_sha256':p.evaluation._hash(raw),'test_fixture':True}
            cfg=sensitivity.SensitivityConfig(base=p.Config(seeds=(17,),clusters=2,p_max=3,min_ld=0,over_cluster_num=3),groups=('candidates',))
            modules=[sensitivity,p,p.hyper,p.graph,p.population]
            original=p.run_seed;count=[]
            def stop(*args,**kwargs):
                if count:raise KeyboardInterrupt()
                result=original(*args,**kwargs);count.append(1);return result
            with patch.object(sensitivity,'verify_bpi2012',return_value=identity), \
                 patch.object(p.management,'DEFAULT_RUNS_ROOT',root/'runs'), \
                 patch.object(p.management,'SOURCE_ROOT',fake), \
                 patch.object(p.management,'_project_modules',return_value=modules),redirect_stdout(io.StringIO()):
                with patch.object(p,'run_seed',side_effect=stop),self.assertRaises(KeyboardInterrupt):
                    sensitivity.run(cfg,raw)
                run=root/'runs/run_001'
                with patch.object(sensitivity,'prepare_selections',side_effect=AssertionError('Do not repeat distance audit')), \
                     patch.object(sensitivity,'build_shared_matrices',side_effect=AssertionError('Do not rebuild frozen matrices')):
                    rows,summary=resume.resume_cli('latest',sensitivity.OUT_DIR,sensitivity.SensitivityConfig,p.Config,sensitivity.run)
            self.assertEqual(len(rows),6)
            self.assertTrue((rows.status=='complete').all(),rows.to_dict('records'))
            self.assertTrue(summary.all_seeds_complete.all())
            progress=resume.read_json(next((run/'resume_history').glob('*/progress.json')))
            self.assertEqual(progress['skipped'],1)
            self.assertEqual(progress['rerun'],5)

    def test_scoring_fingerprint_allows_display_metadata_but_detects_metric_changes(self):
        source=Path(resume.evaluation.__file__).read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            folder=Path(temporary);original=folder/'original.py';original.write_text(source,encoding='utf-8')
            legacy=folder/'legacy.py'
            legacy.write_text(source.replace(', dataset_label=None','').replace('dataset_label or dataset_name','dataset_name'),encoding='utf-8')
            self.assertEqual(resume.scoring_fingerprint(original),resume.scoring_fingerprint(legacy))
            changed=folder/'changed.py'
            changed.write_text(source.replace('noise_threshold=protocol.noise_threshold','noise_threshold=0.5'),encoding='utf-8')
            self.assertNotEqual(resume.scoring_fingerprint(original),resume.scoring_fingerprint(changed))


if __name__=='__main__':unittest.main()
