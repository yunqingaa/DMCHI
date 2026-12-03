import os
from pathlib import Path
from time import perf_counter
import getdata as data
import Hyper_Instance as hyper
import mcentrac
import evaluation

FIXED_PARAMS = {
    "overcluster_num": 50,
    "centroids_per_hyperinstance": 3,
    "num_clusters": 5,
    "min_samples": 3,
    "max_avg_distance": 1.5,
    "target_fitness": 0.95,
    "min_cluster_ratio": 0.2,
    "allocation_strategy": "best_fit",
}

DATASETS = [
    # {"name": "Dataset1", "path": "../data/BPI_Challenge_2012.xes"},
    # {"name": "Dataset2", "path": "../data/BPI_Challenge_2013.xes"},
    # {"name": "Dataset3", "path": "../data/BPI_Challenge_2017.xes"},
    {"name": "Dataset4", "path": "../data/BPI_Challenge_2019.xes"},
    # {"name": "Dataset5", "path": "../data/Hospital Billing.xes"},
    # {"name": "Dataset6", "path": "../data/PermitLog.xes"},
]


BASE_DIR = Path(__file__).resolve().parent


def run():
    # Existing extraction scripts use paths relative to the model directory.
    previous_directory = Path.cwd()
    results = {}
    try:
        os.chdir(BASE_DIR)
        for dataset in DATASETS:
            ds_name = dataset["name"]
            file_path = str((BASE_DIR / dataset["path"]).resolve())
            print(f"Processing {ds_name}")
            started = perf_counter()
            timings = {}
            tick = perf_counter()
            data.readfile(ds_name, file_path)
            timings["feature_extraction"] = perf_counter() - tick
            tick = perf_counter()
            hyper.run_centroid_pipeline(
                dataset_name=ds_name, RAW_XES_PATH=file_path,
                OVER_CLUSTER_NUM=FIXED_PARAMS["overcluster_num"],
                K=FIXED_PARAMS["centroids_per_hyperinstance"],
                MIN_SAMPLES=FIXED_PARAMS["min_samples"],
                MAX_AVG_DISTANCE=FIXED_PARAMS["max_avg_distance"],
            )
            timings["hyperinstance_generation"] = perf_counter() - tick
            tick = perf_counter()
            result = mcentrac.run_mcentrac(
                dataset_name=ds_name,
                num_clusters=FIXED_PARAMS["num_clusters"],
                target_fitness=FIXED_PARAMS["target_fitness"],
                min_cluster_ratio=FIXED_PARAMS["min_cluster_ratio"],
                allocation_strategy=FIXED_PARAMS["allocation_strategy"],
            )
            timings["mcentrac_clustering"] = perf_counter() - tick
            results[ds_name] = evaluation.evaluate_dataset(
                dataset_name=ds_name, cluster_result=result,
                raw_xes_path=file_path, stage_timings=timings,
                pipeline_started_at=started,
            )
    finally:
        os.chdir(previous_directory)
    return results


if __name__ == "__main__":
    all_results = run()
    print("All experiments completed!")
