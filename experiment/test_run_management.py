import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

import run_management as management


class RunManagementTests(unittest.TestCase):
    def test_numbered_runs_and_immutable_input_snapshots(self):
        origin = Path.cwd().resolve()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary)
            run = management.ExperimentRun("synthetic", {"seed": 7}, runs_root=root / "runs")
            product = run.work / "product"
            product.mkdir()
            features = product / "multi_view_features_Dataset1.npz"
            np.savez(features, real_ids=["a", "b", "c"], reduced=np.zeros((3, 2)))
            centroids = product / "centroids_result_Dataset1.json"
            centroids.write_text(json.dumps({"local_0": [["a", 2], ["b", 1]], "local_1": []}))
            folder = run.record_result("Dataset1", "train", {"seed": 7, "ml_train": np.array([[0, 1]])},
                                       {"silhouette": .5, "embedding": np.ones((2, 4))}, seed=7)
            snapshot = next(item for item in run.manifest["files"]
                            if item["path"] == str(centroids.resolve()))
            saved = run.path / snapshot["snapshot"]
            self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), snapshot["sha256"])
            centroids.write_text("{}")
            self.assertIn("local_0", json.loads(saved.read_text()))
            self.assertTrue((folder / "input_arrays.npz").exists())
            for stem in ("summary",):
                self.assertTrue(all((run.path / f"{stem}.{suffix}").exists() for suffix in ("csv", "json", "npz")))
            stats = json.loads((folder / "data_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["actual_valid_traces"], 3)
            self.assertEqual(stats["representatives_per_subcluster"], {"local_0": 2, "local_1": 0})
            rows = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(rows[0]["seed"], 7)
            with np.load(folder / "results.npz", allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored["embedding"], np.ones((2, 4)))
                self.assertEqual(json.loads(stored["records_json"].item()), rows)
                columns = json.loads(stored["columns_json"].item())
                np.testing.assert_array_equal(stored[columns["silhouette"]], [.5])
            second = management.ExperimentRun("synthetic", runs_root=root / "runs")
            self.assertEqual(run.path.name, "run_001")
            self.assertEqual(second.path.name, "run_002")
            self.assertTrue(saved.exists())
            (run.work / "trace_labels.csv").write_text("trace_id,cluster_label\na,0\nb,1\n")
            (run.work / "metrics.csv").write_text("dataset,silhouette\nDataset1,0.5\n")
            run.collect_tables()
            self.assertEqual(len(run.rows), 2)
            self.assertFalse(any("trace_id" in row for row in run.rows))

    def test_managed_execution_isolates_files_restores_globals_and_records_failures(self):
        origin = Path.cwd().resolve()
        with tempfile.TemporaryDirectory(dir=origin) as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            raw = root / "raw.xes"
            raw.write_text("raw input")
            product = source / "product"
            product.mkdir()
            np.savez(product / "multi_view_features_Dataset1.npz", real_ids=["a", "b"])
            (product / "centroids_result_Dataset1.json").write_text('{"h0": [["a", 2]], "h1": []}')
            module = types.ModuleType("synthetic_managed_entry")
            module.__file__ = str(source / "entry.py")
            module.__dict__.update(Path=Path, managed_experiment=management.managed_experiment,
                                   record_step=management.record_step,
                                   DATASETS=[{"name": "Dataset1", "path": str(raw)}],
                                   RESULT_DIR="result", SEED=23, FAIL=False)
            code = '''
@record_step
def train_example(ds_name, seed):
    Path("result/shared.csv").write_text("new output")
    if FAIL:
        raise RuntimeError("synthetic failure")
    return {"silhouette": 0.75}

@managed_experiment
def run():
    global RESULT_DIR
    RESULT_DIR = "modified_during_run"
    return train_example("Dataset1", SEED)
'''
            Path(module.__file__).write_text(code)
            sys.modules[module.__name__] = module
            try:
                exec(compile(code, module.__file__, "exec"), module.__dict__)
                with patch.object(management, "SOURCE_ROOT", source), patch.object(management, "DEFAULT_RUNS_ROOT", root / "runs"):
                    module.run()
                    first = module.run.last_run_dir
                    module.run()
                    second = module.run.last_run_dir
                    self.assertNotEqual(first, second)
                    self.assertEqual(module.RESULT_DIR, "result")
                    self.assertEqual(Path.cwd(), origin)
                    self.assertIsNone(management.current_run())
                    self.assertEqual((first / "_work/result/shared.csv").read_text(), "new output")
                    self.assertEqual((second / "_work/result/shared.csv").read_text(), "new output")
                    manifest = json.loads((first / "data_manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["datasets"]["Dataset1"]["actual_valid_traces"], 2)
                    self.assertEqual(manifest["seeds"], [23])
                    raw_entry = next(row for row in manifest["files"] if row["role"] == "raw_data")
                    self.assertEqual(raw_entry["sha256"], hashlib.sha256(raw.read_bytes()).hexdigest())
                    self.assertEqual(raw_entry["dataset"], "Dataset1")
                    with (first / "summary.csv").open(encoding="utf-8-sig") as stream:
                        summary = list(csv.DictReader(stream))
                    self.assertEqual(float(summary[0]["silhouette"]), .75)
                    self.assertTrue((first / summary[0]["config_path"]).is_file())
                    self.assertTrue((first / summary[0]["result_npz"]).is_file())
                    module.FAIL = True
                    with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                        module.run()
                    failed = module.run.last_run_dir
                    self.assertEqual(json.loads((failed / "status.json").read_text())["status"], "failed")
                    self.assertIsNone(management.current_run())
                    self.assertEqual(Path.cwd(), origin)
                    self.assertTrue((failed / "Dataset1").is_dir())
            finally:
                sys.modules.pop(module.__name__, None)


if __name__ == "__main__":
    unittest.main()
