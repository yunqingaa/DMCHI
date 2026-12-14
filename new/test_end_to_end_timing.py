from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_end_to_end as timing
import time_baselines as baseline_timing
from test_external_baselines import tiny_log


class TimingTests(unittest.TestCase):
    def test_all_baseline_timers_label_original_cases_without_evaluation(self):
        suite = baseline_timing.suite
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary); raw = root / 'tiny.xes'; tiny_log(raw)
            cfg = replace(suite.BaselineConfig(), n_clusters=2, seeds=(42,),
                methods=('concat', 'kmedoids', 'dec', 'entropic', 'mtc'), device='cpu', n_init=2,
                dec=replace(suite.DECConfig(), hidden_dims=(8, 6), latent_dim=2,
                            pretrain_epochs=1, epochs=1, batch_size=8),
                mtc=replace(suite.MTCConfig(), knn=2, hidden_dims_view=(4, 3),
                            hidden_dims_fused=(3, 2), pretrain_epochs=1, epochs=1, memory_gib=.1))
            with patch.object(suite.evaluation, 'evaluate_original_traces',
                              side_effect=AssertionError('No evaluation allowed')), redirect_stdout(io.StringIO()):
                rows = baseline_timing.measure(cfg, [{'name': 'tiny', 'path': str(raw)}])
            self.assertEqual(len(rows), 5)
            for row in rows:
                self.assertEqual(row['status'], 'complete', row)
                self.assertEqual(row['valid_cases'], 18)
                self.assertGreater(row['seconds'], 0)
            self.assertEqual(list(root.iterdir()), [raw])

    def test_fresh_seed_runs_have_no_evaluation_or_persistent_outputs(self):
        origin = Path.cwd()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary); raw = root / 'tiny.xes'; tiny_log(raw)
            cfg = replace(timing.pipeline.Config(), seeds=(42, 43), clusters=2,
                          p_max=3, min_ld=0, over_cluster_num=2)
            output = io.StringIO()
            with patch.object(timing.pipeline.evaluation, 'evaluate_original_traces',
                              side_effect=AssertionError('No evaluation allowed')), \
                 patch.object(timing.pipeline.management, 'ExperimentRun',
                              side_effect=AssertionError('No archives allowed')), \
                 redirect_stdout(output):
                seconds = timing.measure(cfg, [{'name': 'tiny', 'path': str(raw)}])
            self.assertEqual(len(seconds), 2)
            self.assertTrue(all(value > 0 for value in seconds))
            self.assertEqual(Path.cwd(), origin)
            self.assertEqual(list(root.iterdir()), [raw])
            self.assertIn('cases=18', output.getvalue())
            self.assertIn('sample_std=', output.getvalue())


if __name__ == '__main__':
    unittest.main()
