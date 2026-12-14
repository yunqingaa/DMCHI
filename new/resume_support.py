"""Validated continuation of an existing formal ablation/sensitivity run."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, fields
from functools import wraps
import ast
import inspect
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import uuid
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiment"))

import numpy as np
import pm4py
import sklearn
import run_management as management
import trace_evaluation as evaluation

SESSION = ContextVar("new_experiment_resume", default=None)


def active():
    return SESSION.get()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize(value):
    return json.loads(json.dumps(value, sort_keys=True))


def config_equal(saved, current):
    saved = dict(saved); current = dict(current)
    # Infrastructure toggles do not alter the experimental method.
    saved.pop("deduplicate", None); current.pop("deduplicate", None)
    return normalize(saved) == normalize(current)


def owner_alive(run):
    # Also handles older runs that did not record an owner PID: active managed
    # experiments execute in _work on Linux.
    proc = Path("/proc")
    if proc.is_dir():
        for item in proc.iterdir():
            if not item.name.isdigit() or int(item.name) == os.getpid():
                continue
            try:
                if (item / "cwd").resolve() == run / "_work":
                    return True
            except (OSError, RuntimeError):
                pass
    for owner in (run / "execution_owner.json",run / "resume.lock"):
      if owner.is_file():
        data = read_json(owner)
        if data.get("host") == socket.gethostname() and data.get("pid") != os.getpid():
            if os.name != "nt":
                try:
                    os.kill(int(data["pid"]), 0)
                    return True
                except (OSError, ValueError):
                    pass
            else:
                import ctypes
                kernel = ctypes.windll.kernel32
                kernel.OpenProcess.restype = ctypes.c_void_p
                handle = kernel.OpenProcess(0x1000, False, int(data["pid"]))
                if handle:
                    code = ctypes.c_ulong()
                    kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
                    kernel.CloseHandle(ctypes.c_void_p(handle))
                    if code.value == 259:
                        return True
    return False


def register_owner():
    run = management.current_run()
    if run:
        management._json(run.path / "execution_owner.json", {"pid": os.getpid(), "host": socket.gethostname()})


def scoring_fingerprint(path):
    names = {"trace_id_of", "_load_features", "load_trace_features", "_load_log", "discover_and_score", "evaluate_original_traces"}
    class MetadataOnly(ast.NodeTransformer):
        def visit_Dict(self, node):
            pairs = [(key, value) for key,value in zip(node.keys,node.values)
                     if not isinstance(key, ast.Constant) or key.value not in ("dataset", "dataset_id")]
            node.keys = [key for key,_ in pairs]; node.values = [value for _,value in pairs]
            return self.generic_visit(node)
        def visit_Call(self,node):
            node.keywords = [kw for kw in node.keywords if kw.arg not in ("dataset", "dataset_id")]
            return self.generic_visit(node)
        def visit_arguments(self,node):
            pairs = [(arg,default) for arg,default in zip(node.kwonlyargs,node.kw_defaults) if arg.arg != "dataset_label"]
            node.kwonlyargs = [arg for arg,_ in pairs];node.kw_defaults = [default for _,default in pairs]
            return self.generic_visit(node)
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    result = {}
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
                node.body = node.body[1:]
            result[node.name] = ast.dump(MetadataOnly().visit(node),include_attributes=False)
    return result


def locate(run_dir, output_dir):
    if str(run_dir) == "latest":
        choices = [path for path in management.DEFAULT_RUNS_ROOT.glob("run_*")
                   if (path / "_work" / output_dir / "config.json").is_file()]
        if not choices:
            raise FileNotFoundError("No previous run of this experiment was found")
        return max(choices,key=lambda path:int(path.name.split("_")[-1])).resolve()
    path = Path(run_dir).resolve()
    if not (path / "_work" / output_dir / "config.json").is_file():
        raise FileNotFoundError(f"Not a compatible experiment run: {path}")
    return path


def load_config(run_dir, output_dir, config_type, base_type):
    run = locate(run_dir, output_dir)
    document = read_json(run / "_work" / output_dir / "config.json")
    config = dict(document["config"])
    base = dict(config.pop("base"))
    for name in ("seeds", "view_weights"):
        if name in base:base[name] = tuple(base[name])
    unknown = set(base)-{field.name for field in fields(base_type)}
    if unknown:
        raise ValueError(f"Saved configuration has unsupported parameters: {sorted(unknown)}")
    for name in ("groups",):
        if name in config:config[name] = tuple(config[name])
    identity = read_json(run / "_work" / output_dir / "dataset_identity.json")
    return run, config_type(base=base_type(**base), **config), Path(identity["source_path"])


def archive(path, reason):
    session = active()
    path = Path(path).resolve()
    run = session["run"]
    if not path.is_relative_to(run.work.resolve()):
        raise ValueError(f"Refusing to archive outside this run's workspace: {path}")
    target = session["history"] / "incomplete" / path.relative_to(run.work.resolve())
    if target.exists():target = target.with_name(target.name+"_"+uuid.uuid4().hex[:8])
    target.parent.mkdir(parents=True,exist_ok=True)
    path.rename(target)
    session["archives"].append({"original":str(path),"archived":str(target),"reason":reason})
    for manifest in (run.work/"_dedup").glob("*/*/manifest.json"):
        data=read_json(manifest)
        source=Path(data.get("source_dir", ""))
        if source.is_absolute() and source.is_relative_to(path):
            data["source_dir_before_resume_archive"]=str(source)
            data["source_dir"]=str(target/source.relative_to(path))
            management._json(manifest,data)
    return target


def validate_identity(identity):
    session=active()
    if session:
        saved=read_json(session["output"] / "dataset_identity.json")
        for key in ("source_sha256","dataset","dataset_id"):
            if saved.get(key)!=identity.get(key):raise ValueError(f"Resume dataset identity differs: {key}")


def validate_plan(plan):
    if not active():return
    saved=read_json(active()["output"]/"config.json")["variants"]
    if len(saved)!=len(plan):raise ValueError("Experiment grid changed; start a separate run")
    for prior,current in zip(saved,plan):
        if any(prior.get(key)!=current.get(key) for key in ("group","variant","representation","requested_kc")):
            raise ValueError("Experiment variants changed; start a separate run")
        if not config_equal(prior["settings"],current["settings"]):
            raise ValueError("Per-variant algorithm parameters changed; start a separate run")


def restore_file(path, expected_hash):
    path=Path(path)
    if path.is_file() and evaluation._hash(path)==expected_hash:return
    backup=active()["run"].path/"_inputs"/(expected_hash+path.suffix)
    if not backup.is_file() or evaluation._hash(backup)!=expected_hash:
        raise ValueError(f"Resume input missing or changed and no matching snapshot is available: {path}")
    if path.exists():archive(path,"restore immutable input snapshot")
    path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(backup,path)


def validate_inputs(shared, matrix_paths, products):
    shared=Path(shared)
    controls=read_json(shared/"controls.json")
    feature=Path("product/multi_view_features_Dataset1.npz")
    restore_file(feature,controls["feature_sha256"])
    restore_file(shared/"local_subsets.json",controls["local_subsets_sha256"])
    for key,path in matrix_paths.items():
        path=Path(path)
        # Missing/corrupt matrices referenced by a finished seed can be restored
        # from the run's content-addressed input snapshots.
        if not path.is_file():
            for metrics in active()["output"].glob("BPI_Challenge_2012/*/*/seed_*/metrics.json"):
                rows=read_json(metrics)
                if not rows:continue
                cfg=read_json(metrics.parent/"config.json")
                if Path(cfg.get("similarity_path", "")).name==path.name and str(path.resolve())==cfg.get("similarity_path"):
                    restore_file(path,rows[0]["similarity_sha256"]);break
        if not path.is_file():raise ValueError(f"Cannot resume without the frozen matrix: {path}")
        with np.load(path,allow_pickle=False) as stored:
            hashes=json.loads(stored["source_sha256_json"].item())
        product=Path(products[key])
        for name,extension in (("centroids_result","json"),("clusters_variants","json"),("centroid_traces","xes")):
            restore_file(product/f"{name}_Dataset1.{extension}",hashes[name])
        if hashes["multi_view_features"]!=controls["feature_sha256"]:
            raise ValueError("Frozen similarities reference a different original feature population")


def recover_preparation(loader, shared):
    if not active():return None
    try:
        return loader()
    except (OSError,ValueError,KeyError) as error:
        completed=False
        for path in active()["output"].glob("BPI_Challenge_2012/*/*/seed_*/metrics.json"):
            try:
                rows=read_json(path)
                completed |= bool(rows and rows[0].get("status") in ("complete","diagnostic_complete","diagnostic_unassigned"))
            except (OSError,ValueError):pass
        if completed:
            raise ValueError(f"Cannot safely reconstruct frozen inputs after completed results: {error}") from error
        if Path(shared).exists():archive(shared,"interrupted preparation with no completed seed")
        product=Path("product")
        if product.exists():
            previous=archive(product,"interrupted preparation inputs")
            product.mkdir()
            for name in ("multi_view_features_Dataset1.npz","population_Dataset1.json"):
                if (previous/name).is_file():shutil.copy2(previous/name,product/name)
        return None


def completed_seed(folder, params, namespace):
    folder=Path(folder)
    metric=folder/"metrics.json"
    if not metric.is_file():return None
    rows=read_json(metric)
    if not rows:return None
    row=rows[0]
    if row.get("status") not in ("complete","diagnostic_complete","diagnostic_unassigned"):
        return None
    expected=asdict(params["config"]);saved=read_json(folder/"config.json")
    for name in ("group","variant","representation","dataset_id"):
        context=params.get("experiment_context") or {}
        if name in context and name in row and row[name]!=context[name]:
            raise ValueError(f"Finished seed belongs to another configuration: {folder}")
    if int(row["seed"])!=params["seed"] or not config_equal(saved["parameters"],expected):
        raise ValueError(f"Finished seed configuration differs; refusing to overwrite: {folder}")
    if saved.get("original_trace_protocol") != asdict(evaluation.PROTOCOL):
        raise ValueError(f"Evaluation protocol changed since this run: {folder}")
    source=Path(params["similarity_path"])
    if evaluation._hash(source)!=row["similarity_sha256"]:
        raise ValueError(f"Frozen similarity matrix changed: {source}")
    result=folder/"result.npz"
    if not result.is_file():return None
    with np.load(result,allow_pickle=False) as stored:
        labels=stored["hyper_labels"].copy();original=stored["original_cluster_pred"].copy()
        centers=stored["medoid_indices"].copy();stored_ids=stored["trace_ids"].astype(str)
    with np.load(source,allow_pickle=False) as matrix:
        ids=matrix["trace_ids"].astype(str);indices=matrix["trace_node_index"]
        if not np.array_equal(ids,stored_ids) or not np.array_equal(labels[indices],original):
            raise ValueError(f"Finished seed has inconsistent original membership: {folder}")
        if active()["verify_legacy_clustering"]:
            cfg=params["config"]
            outcome=namespace["cluster_hyper_instances"]([matrix[name] for name in
                ("control_flow_similarity","organizational_similarity","performance_similarity")],matrix["case_counts"],
                k=cfg.clusters,weights=cfg.view_weights,candidate_k=cfg.candidate_k,seed=params["seed"],max_iter=cfg.pam_max_iter,
                center_method=cfg.center_method,assignment_mode=cfg.assignment_mode)
            if not np.array_equal(labels,outcome["hyper_labels"]) or not np.array_equal(centers,outcome["medoid_indices"]):
                raise ValueError(f"Updated clustering code differs from completed results: {folder}; start a separate run")
    if row["status"]=="complete" and not all(row.get(key) is not None and np.isfinite(float(row[key])) for key in evaluation.CORE_METRICS):
        return None
    eval_cfg=folder/"evaluation/config.json"
    if eval_cfg.is_file() and read_json(eval_cfg).get("pm4py_version",pm4py.__version__)!=pm4py.__version__:
        raise ValueError("PM4Py version differs from completed evaluations; start a separate run")
    row["result_path"]=str(result.resolve())
    active()["skipped"]+=1
    print(f"{row['dataset']} | {row.get('variant','')} | seed={params['seed']} | resume=completed (skipped)",flush=True)
    return row


def resume_seed(function):
    if getattr(function, "_resume_checkpoint", False):
        return function
    signature=inspect.signature(function)
    namespace=inspect.unwrap(function).__globals__
    @wraps(function)
    def wrapped(*args,**kwargs):
        if not active():return function(*args,**kwargs)
        bound=signature.bind(*args,**kwargs);bound.apply_defaults();params=bound.arguments
        folder=Path(params.get("result_dir") or namespace["OUT_DIR"]/params["ds_name"]/f"seed_{params['seed']}")
        try:
            result=completed_seed(folder,params,namespace)
        except (OSError,json.JSONDecodeError,KeyError,zipfile.BadZipFile,EOFError):
            result=None
        if result is not None:return result
        if folder.exists():archive(folder,"unfinished or failed seed; rerun from its start")
        active()["rerun"]+=1
        return function(*args,**kwargs)
    wrapped._resume_checkpoint = True
    return wrapped


def install_pipeline(pipeline):
    """Attach checkpoints even when an older main.py has no resume import."""
    pipeline.resume_support = sys.modules[__name__]
    pipeline.run_seed = resume_seed(pipeline.run_seed)


@contextmanager
def _resume_run(run_path, output_dir, effective_config):
    run_path=Path(run_path).resolve()
    if management.current_run() is not None:raise RuntimeError("Cannot nest resumed experiments")
    if owner_alive(run_path):raise RuntimeError("This experiment is still running; stop it before resuming")
    saved_config=dict(read_json(run_path/"_work"/output_dir/"config.json")["config"])
    requested=asdict(effective_config)
    if not config_equal(saved_config.pop("base"),requested.pop("base")) or normalize(saved_config)!=normalize(requested):
        raise ValueError("Resume cannot change recorded parameters; start a separate run for new settings")
    lock=run_path/"resume.lock"
    if lock.exists():
        stale=run_path/"resume_history"/f"stale_lock_{uuid.uuid4().hex}.json";stale.parent.mkdir(exist_ok=True)
        lock.rename(stale)
    with lock.open("x",encoding="utf-8") as stream:
        json.dump({"pid":os.getpid(),"host":socket.gethostname()},stream)
    origin=Path.cwd();changes=[];token=None;session_token=None
    try:
        run=management.ExperimentRun.__new__(management.ExperimentRun)
        run.path=run_path;run.work=run_path/"_work";run.runs_root=run_path.parent
        run.config=read_json(run_path/"config.json");run.started=run.config["started_at"]
        run.experiment=run.config["experiment"];run.manifest=read_json(run_path/"data_manifest.json");run.hash_cache={}
        run.rows=read_json(run_path/"summary.json") if (run_path/"summary.json").is_file() else []
        history=run_path/"resume_history"/uuid.uuid4().hex;history.mkdir(parents=True)
        for name in ("config.json","status.json","summary.json","summary.csv","summary.npz","data_manifest.json","artifacts.json"):
            if (run_path/name).is_file():shutil.copy2(run_path/name,history/name)
        output=run.work/output_dir
        for path in list(output.glob("*.*"))+list(output.glob("*/raw.*"))+list(output.glob("*/summary.*")):
            target=history/"previous_tables"/path.relative_to(output);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        versions=run.config.get("config",{}).get("new_similarity_variant",{}).get("versions",{})
        for name,version in (("numpy",np.__version__),("sklearn",sklearn.__version__)):
            if name in versions and versions[name]!=version:raise ValueError(f"{name} version changed; start a separate run")
        prior=run_path/"source/trace_evaluation.py"
        if prior.is_file() and scoring_fingerprint(prior)!=scoring_fingerprint(evaluation.__file__):
            raise ValueError("Scoring implementation changed beyond dataset display metadata; start a separate run")
        old_cluster=run_path/"source/new/similarity_clustering.py"
        current=Path(__file__).parent/"similarity_clustering.py"
        old_pam=run_path/"source/baselines/sequence_kmedoids.py"
        current_pam=Path(__file__).resolve().parents[1]/"experiment/baselines/sequence_kmedoids.py"
        session={"run":run,"output":output,"history":history,"skipped":0,"rerun":0,"archives":[],
                 "verify_legacy_clustering":not old_cluster.is_file() or evaluation._hash(old_cluster)!=evaluation._hash(current)
                    or not old_pam.is_file() or evaluation._hash(old_pam)!=evaluation._hash(current_pam)}
        sources=[]
        for source in Path(__file__).parent.iterdir():
            if source.suffix in (".py",".md") and not source.name.startswith("test_"):
                (history/"source").mkdir(exist_ok=True);shutil.copy2(source,history/"source"/source.name)
                sources.append({"path":str(source.name),"sha256":evaluation._hash(source)})
        management._json(history/"source_manifest.json",sources)
        management._json(history/"resume.json",{"started_at":management._now(),"effective_config":asdict(effective_config),
            "legacy_clustering_validation":session["verify_legacy_clustering"],"argv":sys.argv})
        for module in management._project_modules():
            for key,value in list(vars(module).items()):
                if key.isupper() and not key.startswith("_"):changes.append((vars(module),key,value))
        token=management._ACTIVE.set(run);session_token=SESSION.set(session)
        os.chdir(run.work);register_owner();run.status("running")
        yield session
        run.status("partial" if session.get("partial",False) else "complete")
    except BaseException as error:
        if token is not None:run.status("interrupted" if isinstance(error,KeyboardInterrupt) else "failed",f"{type(error).__name__}: {error}")
        raise
    finally:
        if token is not None:
            try:
                run.rows=[row for row in run.rows if row.get("operation")!="report_table"]
                run.collect_tables();run.flush()
                management._json(history/"progress.json",{key:session[key] for key in ("skipped","rerun","archives")})
                management._json(run.path/"artifacts.json",[
                    {"path":run.relative(path),"sha256":evaluation._hash(path),"size_bytes":path.stat().st_size}
                    for path in run.work.rglob("*") if path.is_file() and path.suffix in
                    {".csv",".json",".jsonl",".npz",".npy",".pnml",".pt",".png",".pdf"}])
            finally:
                os.chdir(origin)
                for namespace,key,value in reversed(changes):namespace[key]=value
                SESSION.reset(session_token);management._ACTIVE.reset(token)
                lock.unlink(missing_ok=True)
        else:
            lock.unlink(missing_ok=True)


@contextmanager
def resume_run(run_path, output_dir, effective_config):
    with management._LOCK:
        with _resume_run(run_path,output_dir,effective_config) as session:
            yield session


def resume_cli(run_dir, output_dir, config_type, base_type, runner):
    run_path,config,raw=load_config(run_dir,output_dir,config_type,base_type)
    with resume_run(run_path,output_dir,config) as session:
        result=runner(config,raw)
        if isinstance(result,tuple):
            rows=result[0]
            session["partial"]=bool((rows.status=="failed").any() or (rows.evaluation_status=="partial").any())
    print(f"Experiment resumed and archived: {run_path}",flush=True)
    return result
