"""BPI2012 sensitivity of view weights, final-center candidates, p_max and edit bounds."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation
from dataset_identity import verify_bpi2012, BPI2012_NAME
from selection_audit import prepare_candidate_tables, close_candidate_tables, select_with_audit, histogram_summary

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

pipeline = ablation.pipeline
resume_support = ablation.resume_support
OUT_DIR = Path("result/bpi2012_sensitivity")
RAW_LOG_PATH = pipeline.PROJECT_DIR / "data/BPI_Challenge_2012.xes"
GROUPS = ("weights", "candidates", "pmax", "lower", "upper")


@dataclass(frozen=True)
class SensitivityConfig:
    base: pipeline.Config = pipeline.Config(view_weights=(.8,.1,.1), assignment_mode="centers_topk")
    groups: tuple = GROUPS
    per_control: bool = True
    audit_only: bool = False
    min_trigger_rate: float = 0.
    run_inactive_thresholds: bool = False
    distance_memory_gib: float = 2.


def configurations(config):
    base = replace(config.base, center_method="pam", assignment_mode="centers_topk", candidate_k=5, view_weights=(.8,.1,.1))
    result = []
    if "weights" in config.groups:
        for i, weights in enumerate(((.5,.25,.25),(.6,.2,.2),(.7,.15,.15),(.8,.1,.1),(.9,.05,.05),(1.,0.,0.)),1):
            result.append(("weights",f"W{i}",str(weights),replace(base,view_weights=weights),None))
        if config.per_control:
            result.append(("weight_control","WS_PER","PER-dominant supplemental",replace(base,view_weights=(.1,.1,.8)),None))
    if "candidates" in config.groups:
        for kc in (1,3,5,10,20):
            result.append(("candidates",f"KC_{kc}",f"Top-{kc} final centers",replace(base,candidate_k=kc),kc))
        result.append(("candidates","KC_All","All final centers",replace(base,assignment_mode="all"),"All"))
    if "pmax" in config.groups:
        for p in (1,2,3,5):
            result.append(("pmax",f"P{p}",f"p_max={p}",replace(base,p_max=p),None))
    if "lower" in config.groups:
        for lower in (1,2,3):
            result.append(("lower",f"L{lower}",f"d_min={lower}",replace(base,min_ld=lower),None))
    if "upper" in config.groups:
        for upper in (20,30,50,75):
            result.append(("upper",f"U{upper}",f"d_max={upper}",replace(base,max_ld=upper),None))
    return result


def selection_key(settings):
    return (int(settings.p_max),float(settings.min_ld),float(settings.max_ld))


def selection_id(key):
    return "selection_" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]


def threshold_screen(group, settings, audit, config):
    is_reference = selection_key(settings) == selection_key(config.base)
    if group not in ("lower","upper") or is_reference:
        return {"skip":False,"screening_reason":"reference retained" if is_reference else "not a threshold sweep"}
    triggers = audit[f"{group}_rejected_candidates"]
    rate = audit[f"{group}_rejection_rate"]
    inactive = triggers == 0 or rate < config.min_trigger_rate
    return {"skip":bool(inactive and not config.run_inactive_thresholds),
        "threshold_triggers":triggers,"threshold_trigger_rate":rate,
        "screening_reason":("no trigger" if triggers==0 else "below configured min_trigger_rate" if inactive else "active threshold")}


def prepare_selections(config, source, plan):
    base=config.base
    hyper=pipeline.hyper
    hyper.SEED=42;hyper.REQUIRE_FULL_TRACE_COVERAGE=True
    feature=pipeline.population.prepare_dataset("Dataset1",source,max_cases=base.max_cases,population_seed=base.population_seed)
    subsets, subset_path=hyper.generate_fine_grained_clusters("Dataset1",base.over_cluster_num)
    id2seq,id2freq=hyper.load_trace_mapping("Dataset1")
    members=[str(tid) for entries in subsets.values() for entry in entries for tid in entry]
    if len(members)!=len(set(members)) or set(members)!=set(id2seq):
        raise ValueError("Fixed local subsets must retain every original valid case exactly once")
    root=OUT_DIR/"shared";root.mkdir(parents=True,exist_ok=True)
    shutil.copy2(subset_path,root/"local_subsets.json")
    started=time.perf_counter()
    tables,histograms=prepare_candidate_tables(subsets,id2seq,id2freq,root/"token_distance_cache",
                                             distance_bytes=int(config.distance_memory_gib*1024**3))
    reps={}
    # Freeze the same union definition even when only one sensitivity group runs.
    reference_plan=configurations(replace(config,groups=GROUPS))
    keys=sorted({selection_key(settings) for _,_,_,settings,_ in reference_plan}|{selection_key(base)})
    try:
        for key in keys:
            selected,local_audit,total=select_with_audit(tables,*key)
            selected={node:selected[node] for node in sorted(subsets,key=str)}
            folder=root/selection_id(key);product=folder/"product";product.mkdir(parents=True,exist_ok=False)
            pipeline.save_json(product/"centroids_result_Dataset1.json",selected)
            shutil.copy2(subset_path,product/"clusters_variants_Dataset1.json")
            ablation.export_selected(source,selected,product/"centroid_traces_Dataset1.xes")
            rep_ids={tid for values in selected.values() for tid,_ in values}
            total.update(representative_count=len(rep_ids),representative_trace_ratio=len(rep_ids)/len(members),
                original_trace_retention_ratio=1., valid_cases=len(members), fixed_hyper_instances=len(subsets),
                within_hyper_sequence_coverage_ratio=sum(tuple(id2seq[str(next(iter(entry)))]) in
                    {tuple(id2seq[tid]) for tid,_ in selected[node]} for node,entries in subsets.items() for entry in entries)/len(members))
            pipeline.save_tables(folder,"selection_audit",local_audit)
            pipeline.save_json(folder/"selection_summary.json",{"p_max":key[0],"d_min":key[1],"d_max":key[2],**total})
            reps[key]={"selected":selected,"product":product,"audit":total,"folder":folder}
    finally:
        close_candidate_tables(tables)
    reference=reps[selection_key(base)]["selected"]
    for record in reps.values():
        record["audit"]["representation_identical_to_reference"]=record["selected"]==reference
    histogram_rows=[{"unit":unit,"distance":int(distance),"pair_count":int(count)} for unit,histogram in histograms.items()
                    for distance,count in histogram.items()]
    pipeline.save_tables(root,"edit_distance_histograms",histogram_rows)
    pipeline.save_json(root/"edit_distance_distribution.json",{
        "dataset":BPI2012_NAME,"distance":"unnormalized activity-token Levenshtein",
        "scope":"within fixed local subsets; not all pairs across the whole log",
        "unique_variant_pairs":"deduplicated candidate variants; excludes identical variants",
        "original_trace_pairs":"local original multiplicity weighting; identical variants included at distance zero",
        "summaries":{unit:histogram_summary(histogram) for unit,histogram in histograms.items()},
        "distance_audit_seconds":time.perf_counter()-started})
    pipeline.save_json(root/"controls.json",{"local_subsets_sha256":pipeline.evaluation._hash(root/"local_subsets.json"),
        "feature_sha256":pipeline.evaluation._hash(feature),"fixed_hyper_instances":len(subsets),"valid_original_cases":len(members),
        "local_partition_seed":42,"candidate_ranking":"authoritative feature frequency; mean token distance; token tuple; original ID",
        "bounds":"strict d_min < distance < d_max against every selected representative",
        "reject_attribution":"lower and upper can both reject a candidate; overlap recorded separately; capacity-unexamined is not distance rejection"})
    return reps


def build_shared_matrices(reps, needed, base):
    graph=pipeline.graph
    union={tid for record in reps.values() for values in record["selected"].values() for tid,_ in values}
    # Freeze one union vocabulary before any parameter configuration builds similarities.
    # Read the validated original source from the immutable run config, not from a centroid log.
    identity=json.loads((OUT_DIR/"dataset_identity.json").read_text(encoding="utf-8"))
    ablation.export_selected(identity["source_path"],{"union":[(tid,1) for tid in sorted(union)]},Path("product/centroid_traces_Dataset1.xes"))
    graph.initialize_global_vocabs(["Dataset1"],rebuild=True)
    shutil.copy2(graph._vocab_path(graph._vocab_names(["Dataset1"])),OUT_DIR/"shared/vocabulary.json")
    ablation.stage(reps[selection_key(base)]["product"])
    traces,selected=graph.load_data("Dataset1")
    instances=graph.build_hyper_instances(traces,selected,"Dataset1")
    scalers=[StandardScaler().fit(matrix) for matrix in pipeline.raw_hyper_features(instances)]
    pipeline.save_json(OUT_DIR/"shared/shared_feature_scalers.json",{
        name:{"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist()} for name,scaler in zip(("CF","ORG","PER"),scalers)})
    reference_arrays=None
    for key in sorted(needed):
        record=reps[key];ablation.stage(record["product"])
        path=record["folder"]/"similarities.npz"
        pipeline.prepare_similarities("Dataset1",feature_scalers=scalers,output_path=path)
        with np.load(path) as saved:
            arrays=[saved[name].copy() for name in ("node_cluster_ids","trace_ids","trace_node_index","case_counts")]
        if reference_arrays is None:reference_arrays=arrays
        elif not all(np.array_equal(a,b) for a,b in zip(arrays,reference_arrays)):
            raise ValueError("Parameter change altered fixed hyper-instance membership/count")
        record["similarity_path"]=path


def restore_selections(config, plan):
    root=OUT_DIR/"shared";reps={}
    for path in root.glob("selection_*/selection_summary.json"):
        document=resume_support.read_json(path)
        key=(int(document.pop("p_max")),float(document.pop("d_min")),float(document.pop("d_max")))
        product=path.parent/"product"
        selected=resume_support.read_json(product/"centroids_result_Dataset1.json")
        reps[key]={"selected":selected,"product":product,"audit":document,"folder":path.parent}
    required={selection_key(config.base)}|{selection_key(settings) for _,_,_,settings,_ in plan}
    if not required<=set(reps):raise ValueError("Saved selection audit is incomplete")
    reference=reps[selection_key(config.base)]["selected"]
    for record in reps.values():
        record["audit"]["representation_identical_to_reference"]=record["selected"]==reference
    screens={tag:threshold_screen(group,settings,reps[selection_key(settings)]["audit"],config) for group,tag,_,settings,_ in plan}
    needed={selection_key(config.base)}|{selection_key(settings) for _,tag,_,settings,_ in plan if not screens[tag]["skip"]}
    if not config.audit_only:
        paths={key:reps[key]["folder"]/"similarities.npz" for key in needed}
        resume_support.validate_inputs(root,paths,{key:reps[key]["product"] for key in needed})
        for key,path in paths.items():reps[key]["similarity_path"]=path
    else:
        controls=resume_support.read_json(root/"controls.json")
        resume_support.restore_file(Path("product/multi_view_features_Dataset1.npz"),controls["feature_sha256"])
    return reps


def summarize(rows,seeds):
    summary=ablation.summarize(rows,seeds)
    raw=pd.DataFrame(rows)
    summary['status']=pd.Series(index=summary.index,dtype=object)
    summary['requested_kc']=pd.Series(index=summary.index,dtype=object)
    for index,item in summary.iterrows():
        group=raw[raw.variant==item.variant]
        statuses=set(group.status)
        summary.loc[index,"status"]=("skipped_inactive_threshold" if statuses=={"skipped_inactive_threshold"} else
            "failed" if statuses=={"failed"} else "evaluated" if bool(item.all_seeds_complete) else "partial")
        for key in ("requested_kc","p_max","d_min","d_max"):
            summary.loc[index,key]=group[key].iloc[0]
        for key in ("effective_candidate_centers","representative_count","representative_trace_ratio","original_trace_retention_ratio",
                    "within_hyper_sequence_coverage_ratio","lower_rejected_candidates","upper_rejected_candidates","both_rejected_candidates",
                    "capacity_not_examined_candidates","fixed_hyper_instances","fallback_rate","similarity_seconds"):
            values=pd.to_numeric(group[key],errors="coerce") if key in group else pd.Series(dtype=float)
            ready=len(values)==len(seeds) and bool(np.isfinite(values).all())
            summary.loc[index,f"{key}_mean"]=float(values.mean()) if ready else None
            summary.loc[index,f"{key}_std"]=float(values.std(ddof=1)) if ready and len(seeds)>1 else None
    return summary


def candidate_comparisons(rows):
    raw=pd.DataFrame(rows);output=[]
    for seed,group in raw[raw.group=="candidates"].groupby("seed"):
        refs=group[group.variant=="KC_All"]
        if refs.empty or refs.iloc[0].status!="complete":continue
        ref=refs.iloc[0]
        for _,row in group[group.variant!="KC_All"].iterrows():
            if row.status!="complete":continue
            with np.load(ref.result_path) as a,np.load(row.result_path) as b:
                for key in ("fused_similarity","medoid_indices","trace_ids","trace_node_index"):
                    if not np.array_equal(a[key],b[key]):raise ValueError("k_c sweep changed controlled centers or memberships")
                labels_a,labels_b=a["original_cluster_pred"],b["original_cluster_pred"]
                record={"dataset":BPI2012_NAME,"seed":seed,"variant":row.variant,"requested_kc":row.requested_kc,
                    "effective_candidate_centers":row.effective_candidate_centers,"labels_identical":bool(np.array_equal(labels_a,labels_b)),
                    "label_agreement":float(np.mean(labels_a==labels_b)),"fallback_count":row.fallback_count}
            record.update({f"{key}_delta":ablation.exploratory.metric_delta(row,ref,key) for key in pipeline.evaluation.CORE_METRICS})
            output.append(record)
    return pd.DataFrame(output)


@pipeline.management.managed_experiment
def run(config=None,raw_path=None):
    config=config or SensitivityConfig();base=config.base
    backend=pipeline.evaluation_compat.backend_info()
    if not config.groups or len(set(config.groups))!=len(config.groups) or set(config.groups)-set(GROUPS):
        raise ValueError("Unknown, empty or duplicate sensitivity groups")
    if not base.seeds or len(set(base.seeds))!=len(base.seeds) or any(isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32 for seed in base.seeds):
        raise ValueError("Require distinct integer random seeds")
    if not np.isfinite(config.min_trigger_rate) or not 0<=config.min_trigger_rate<=1:
        raise ValueError("min_trigger_rate must be finite and in [0,1]")
    if not np.isfinite(config.distance_memory_gib) or config.distance_memory_gib<=0:
        raise ValueError("Distance matrix budget must be finite and positive")
    source=Path(raw_path or RAW_LOG_PATH).resolve();identity=verify_bpi2012(source)
    resume_support.validate_identity(identity)
    resume_support.register_owner()
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    if not resume_support.active():pipeline.save_json(OUT_DIR/"dataset_identity.json",identity)
    active=pipeline.management.current_run()
    if active:
        active.manifest["datasets"].setdefault("Dataset1",{"steps":[]}).update(display_name=BPI2012_NAME,raw_source_identity=identity)
        active.archive_file(source,"raw_data","Dataset1");active.flush()
    scope="formal" if len(base.seeds)==5 and base.max_cases is None and base.clusters==5 else "preexperiment"
    if not resume_support.active():pipeline.snapshot_new_sources(config,[{"name":BPI2012_NAME,"path":str(source),"internal_business_rule_id":"Dataset1"}])
    plan=configurations(config)
    resume_support.validate_plan([{"group":group,"variant":tag,"requested_kc":kc,"settings":asdict(settings)}
                                  for group,tag,_,settings,kc in plan])
    if not resume_support.active():pipeline.save_json(OUT_DIR/"config.json",{"config":asdict(config),"run_scope":scope,
        "evaluation_backend":backend,
        "candidate_definition":"top-k FINAL PAM centers by fused similarity; no hyper-instance-neighbor intersection",
        "equivalence":"K=5 clips requested k_c>=5 to all five centers; same-score ranking retains nearest center even at k_c=1",
        "variants":[{"group":group,"variant":tag,"label":label,"requested_kc":kc,"settings":asdict(settings)} for group,tag,label,settings,kc in plan]})
    restored=resume_support.recover_preparation(lambda:restore_selections(config,plan),OUT_DIR/"shared")
    reps=restored if restored is not None else prepare_selections(config,source,plan)
    screens={tag:threshold_screen(group,settings,reps[selection_key(settings)]["audit"],config) for group,tag,_,settings,_ in plan}
    if not resume_support.active() or restored is None:pipeline.save_tables(OUT_DIR,"threshold_screening",[
        {"group":group,"variant":tag,"p_max":settings.p_max,"d_min":settings.min_ld,"d_max":settings.max_ld,
         **reps[selection_key(settings)]["audit"],**screens[tag]} for group,tag,_,settings,_ in plan if group in ("lower","upper")])
    if config.audit_only:
        print(f"{BPI2012_NAME} | audit-only complete: {OUT_DIR.resolve()} (no PAM clustering or quality evaluation)",flush=True)
        return {"audit_only":True,"output_path":str(OUT_DIR.resolve())}
    needed={selection_key(base)}|{selection_key(settings) for _,tag,_,settings,_ in plan if not screens[tag]["skip"]}
    if restored is None:build_shared_matrices(reps,needed,base)
    rows=[]
    for group,tag,label,settings,kc in plan:
        record=reps[selection_key(settings)];ablation.stage(record["product"])
        for seed in base.seeds:
            context={"dataset":BPI2012_NAME,"dataset_name":BPI2012_NAME,"dataset_id":"Dataset1","raw_source_sha256":identity["source_sha256"],
                "group":group,"variant":tag,"variant_label":label,"representation":selection_id(selection_key(settings)),
                "requested_kc":str(kc) if kc is not None else "5","p_max":settings.p_max,"d_min":settings.min_ld,"d_max":settings.max_ld,
                "run_scope":scope,"publication_eligible":scope=="formal",**record["audit"]}
            folder=OUT_DIR/"BPI_Challenge_2012"/group/tag/f"seed_{seed}"
            if screens[tag]["skip"]:
                row={**context,"seed":seed,"status":"skipped_inactive_threshold","evaluation_status":"not_run","diagnostic_only":False,
                    "publication_eligible":False,"center_method":"pam","assignment_mode":"centers_topk","candidate_k":settings.candidate_k,
                    "weight_cf":settings.view_weights[0],"weight_org":settings.view_weights[1],"weight_per":settings.view_weights[2],
                    **{key:None for key in pipeline.evaluation.CORE_METRICS},"skip_reason":screens[tag]["screening_reason"]}
                if resume_support.active() and (folder/"metrics.json").is_file():
                    previous=resume_support.read_json(folder/"metrics.json")
                    if previous and previous[0].get("status")=="skipped_inactive_threshold":
                        if not resume_support.config_equal(resume_support.read_json(folder/"config.json")["parameters"],asdict(settings)):
                            raise ValueError("Skipped threshold configuration differs from checkpoint")
                        row=previous[0];resume_support.active()["skipped"]+=1
                    else:
                        resume_support.archive(folder,"incomplete threshold record")
                        pipeline.save_json(folder/"config.json",{"parameters":asdict(settings),"screening":screens[tag]})
                        pipeline.save_tables(folder,"metrics",[row])
                else:
                    if resume_support.active() and folder.exists():resume_support.archive(folder,"incomplete threshold record")
                    pipeline.save_json(folder/"config.json",{"parameters":asdict(settings),"screening":screens[tag]})
                    pipeline.save_tables(folder,"metrics",[row])
            else:
                row=pipeline.run_seed("Dataset1",seed,settings,str(source),record["similarity_path"],result_dir=folder,experiment_context=context)
            rows.append(row)
            pipeline.save_tables(OUT_DIR,"sensitivity_raw",rows)
            summary=summarize(rows,base.seeds);pipeline.save_tables(OUT_DIR,"sensitivity_summary",summary)
            pipeline.save_tables(OUT_DIR,"candidate_label_comparisons",candidate_comparisons(rows))
            for done in {item["group"] for item in rows}:
                pipeline.save_tables(OUT_DIR/done,"raw",[item for item in rows if item["group"]==done])
                pipeline.save_tables(OUT_DIR/done,"summary",summary[summary.group==done])
    visible=["dataset","group","variant","variant_label","status","full_coverage_seeds","expected_seeds"]+[
        f"{key}_{stat}" for key in pipeline.evaluation.CORE_METRICS for stat in ("mean","std")]
    print(summary[visible].to_string(index=False),flush=True)
    return pd.DataFrame(rows),summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    parser.add_argument("--raw-log",type=Path,default=RAW_LOG_PATH)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(pipeline.SEEDS))
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--check-evaluator",action="store_true",help="Inspect evaluation API compatibility and exit before preprocessing")
    parser.add_argument("--no-per-control",action="store_true")
    parser.add_argument("--min-trigger-rate",type=float,default=0.)
    parser.add_argument("--run-inactive-thresholds",action="store_true")
    parser.add_argument("--distance-memory-gib",type=float,default=2.)
    parser.add_argument("--max-cases",type=int,help="Debug subset; marks run preexperiment")
    parser.add_argument("--over-cluster-num",type=int)
    parser.add_argument("--no-dedup",action="store_true")
    parser.add_argument("--resume",nargs="?",const="latest",type=str,help="Continue an existing run using its recorded parameters")
    args=parser.parse_args()
    if args.resume is not None:
        if any(arg.startswith("--") and arg!="--resume" for arg in sys.argv[1:]):
            parser.error("Use --resume [run_directory] alone; original parameters are restored automatically")
        return resume_support.resume_cli(args.resume,OUT_DIR,SensitivityConfig,pipeline.Config,run)
    if args.check_evaluator:
        print(json.dumps(pipeline.evaluation_compat.backend_info(),ensure_ascii=False,indent=2))
        return
    base=pipeline.Config(seeds=tuple(args.seeds),view_weights=(.8,.1,.1),assignment_mode="centers_topk",
                         max_cases=args.max_cases,over_cluster_num=args.over_cluster_num,deduplicate=not args.no_dedup)
    run(SensitivityConfig(base=base,groups=tuple(args.groups),per_control=not args.no_per_control,audit_only=args.audit_only,
        min_trigger_rate=args.min_trigger_rate,run_inactive_thresholds=args.run_inactive_thresholds,distance_memory_gib=args.distance_memory_gib),args.raw_log)


if __name__=="__main__":main()
