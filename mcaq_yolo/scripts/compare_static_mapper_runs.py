"""Integrity-checked comparison of fixed-order-seed mapper models on unseen cohort."""
import argparse
import hashlib
import json
from pathlib import Path
from .merge_pretrained_runs import REQUIRED,merge_runs

BASE={"direct_fp32","uniform4","uniform8","adaptive_bias_calibrated","adaptive_prior"}
TRAINED={"adaptive_learned","adaptive_learned_shuffled"}
REBUDGET={"adaptive_learned_rebudgeted","adaptive_learned_rebudgeted_shuffled"}


def compare(baseline,replicates,manifests,split,prior_training):
    if len(manifests)!=3 or len(replicates)<1:
        raise ValueError("need three validation manifests and at least one completed training replicate")
    cohorts=[]
    for manifest in manifests:
        ids={x["image_id"] for x in manifest["images"]}
        hashes={x["image_sha256"] for x in manifest["images"]}
        if len(ids)!=500 or len(hashes)!=500:
            raise ValueError("cohort not 500 unique images")
        cohorts.append((ids,hashes))
    groups=[({"id":i,"hash":h},idx) for idx,(i,h) in enumerate(cohorts)]
    splits=split["splits"]
    for k,count in (("calibration",16),("training",80),("development",32)):
        vals=splits[k]
        i={r["image_id"] for r in vals};h={r["image_sha256"] for r in vals}
        if len(i)!=count or len(h)!=count:
            raise ValueError("invalid train/cal/dev split")
        groups.append(({"id":i,"hash":h},k))
    for a,(first,_) in enumerate(groups):
        if any(first["id"]&second["id"] or first["hash"]&second["hash"] for second,_ in groups[a+1:]):
            raise ValueError("cohort/split leakage")
    third=manifests[-1]
    if (third.get("selection_offset")!=1000 or baseline["validation_image_ids"]!=[v["image_id"] for v in third["images"]]
        or baseline["annotation_sha256"]!=third["subset_annotation_sha256"]):
        raise ValueError("wrong test cohort")
    if set(baseline["modes"])!=BASE or baseline["prior_mapper_sha256"]!=prior_training["mapper_sha256"]:
        raise ValueError("wrong or incomplete baseline")
    all_runs=[baseline]+[r for r,_ in replicates]
    if any(r["activation_calibration"]!="envelope" or any(r[k]!=baseline[k] for k in REQUIRED) for r in all_runs):
        raise ValueError("nonmatching experiment or range method")
    all_modes=[m for r in all_runs for m in r["modes"].values()]
    if len({m["input_digest_sha256"] for m in all_modes})!=1:
        raise ValueError("mismatched actual input bytes")
    cal_ids=[v["image_id"] for v in splits["calibration"]]
    if baseline["calibration_image_ids"]!=cal_ids:
        raise ValueError("wrong calibration IDs")
    for mode in all_modes:
        if not mode.get("prediction_sha256"):
            raise ValueError("missing raw prediction hash")
        if mode["bit_diagnostics"]:
            if mode["observed_calibration_ids"]!=cal_ids or sum(mode["tile_histogram"].values())!=42000:
                raise ValueError("calibration or 500-image tile count mismatch")
            if any(not r["frozen"] or r["batches"]!=16 for r in mode["activation_ranges"]["levels"].values()):
                raise ValueError("range not frozen over all calibration inputs")
    effects={}
    output={}
    for r,t in replicates:
        seed=str(t["order_seed"])
        if seed in output or set(r["modes"]) not in (TRAINED,TRAINED|REBUDGET) or r["learned_mapper_sha256"]!=t["mapper_sha256"] or t["checkpoint_sha256"]!=r["checkpoint_sha256"]:
            raise ValueError("wrong or incomplete trained replicate")
        if t["seed"]!=42 or len(t["steps"])!=640 or t["epochs"]!=8:
            raise ValueError("training schedule differs")
        for split_key, field in (("calibration","calibration_ids"),("training","train_ids"),("development","development_ids")):
            if t[field]!=[v["image_id"] for v in splits[split_key]]:
                raise ValueError("wrong training split IDs")
            if any(t["input_images"][str(v["image_id"])]!=v["image_sha256"] for v in splits[split_key]):
                raise ValueError("different train/dev/calibration image bytes")
        if any(t[k]!=0 for k in ("detector_max_abs_change","morphology_max_abs_change","quantizer_max_abs_change","mapper_bn_buffer_max_abs_change")):
            raise ValueError("a frozen training component changed")
        if t["mapper_max_abs_change"]<=0 or t["first_step_task_only_gradient_l2"]<=0:
            raise ValueError("mapper optimization did not occur")
        if t["static_training_calibration"]["range_vectors_sha256"]!=t["static_training_range_digest_after"]:
            raise ValueError("training calibration changed")
        a,b=r["modes"]["adaptive_learned"],r["modes"]["adaptive_learned_shuffled"]
        if a["activation_ranges"]["range_vectors_sha256"]!=b["activation_ranges"]["range_vectors_sha256"] or a["tile_histogram"]!=b["tile_histogram"] or a["bit_diagnostics"]["element_mean_bits"]!=b["bit_diagnostics"]["element_mean_bits"]:
            raise ValueError("shuffled range or precision budget not matched")
        candidates={**baseline["modes"],"adaptive_learned_shuffled":b}
        effects[seed]={name:dict(AP50_difference_pp=100*(a["official"]["AP50"]-m["official"]["AP50"]),
                                AP50_95_difference_pp=100*(a["official"]["AP"]-m["official"]["AP"]))
                        for name,m in candidates.items()}
        if REBUDGET <= r["modes"].keys():
            x,y=[r["modes"][n] for n in ("adaptive_learned_rebudgeted","adaptive_learned_rebudgeted_shuffled")]
            if x["activation_ranges"]["range_vectors_sha256"]!=y["activation_ranges"]["range_vectors_sha256"] or x["tile_histogram"]!=y["tile_histogram"] or x["bit_diagnostics"]["element_mean_bits"]!=y["bit_diagnostics"]["element_mean_bits"]:
                raise ValueError("rebudgeted shuffled ranges or budget differ")
            candidates={**baseline["modes"],"adaptive_learned_rebudgeted_shuffled":y}
            effects[seed+"_rebudgeted"]={name:dict(AP50_difference_pp=100*(x["official"]["AP50"]-m["official"]["AP50"]),
                                       AP50_95_difference_pp=100*(x["official"]["AP"]-m["official"]["AP"]))
                                        for name,m in candidates.items()}
        output[seed]=r
    return dict(baselines=baseline,trained_replicates=output,effects=effects,
                disjointness_verified=True,training_replicates=len(replicates))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines",type=Path,nargs="+",required=True)
    p.add_argument("--replicate",action="append",nargs=2,type=Path,required=True,metavar=("RESULT","TRAINING"))
    p.add_argument("--primary-rebudgeted",type=Path,help="optional first replicate calibration-only extra arms")
    p.add_argument("--manifests",type=Path,nargs=3,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--prior-training",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    def load(path): return json.loads(path.read_text())
    result=compare(merge_runs([load(x) for x in args.baselines]),[(merge_runs([load(r)]+([load(args.primary_rebudgeted)] if i==0 and args.primary_rebudgeted else [])),load(t)) for i,(r,t) in enumerate(args.replicate)],
                   [load(x) for x in args.manifests],load(args.split),load(args.prior_training))
    result["manifest_sha256"]={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in args.manifests}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
