"""Compare predeclared static ranges on the next disjoint 500-image COCO cohort."""
import argparse
import hashlib
import json
from pathlib import Path

from .merge_pretrained_runs import merge_runs, REQUIRED

MODES = {"uniform4", "uniform8", "adaptive_learned", "adaptive_bias_calibrated",
         "adaptive_learned_shuffled"}


def compare(fp, ema, envelope, prior_manifest, next_manifest, training):
    """Prove matching experimental inputs, no ID/hash leakage, and matching map budgets."""
    if fp.get("activation_calibration") != "ema" or ema.get("activation_calibration")!="ema" or envelope.get("activation_calibration")!="envelope":
        raise ValueError("expected direct FP32, original EMA and sequential envelope groups")
    if any(fp[k]!=ema[k] or fp[k]!=envelope[k] for k in REQUIRED):
        raise ValueError("different experimental data/settings")
    if set(fp["modes"])!={"direct_fp32"} or set(ema["modes"])!=MODES or set(envelope["modes"])!=MODES:
        raise ValueError("missing predeclared arm")
    if ema["learned_mapper_sha256"]!=training["mapper_sha256"] or envelope["learned_mapper_sha256"]!=training["mapper_sha256"]:
        raise ValueError("wrong trained mapper")
    if fp["checkpoint_sha256"]!=training["checkpoint_sha256"] or fp["calibration_image_ids"]!=training["calibration_ids"]:
        raise ValueError("different detector or calibration inputs")
    past_ids={r["image_id"] for r in prior_manifest["images"]}
    past_hash={r["image_sha256"] for r in prior_manifest["images"]}
    new_ids=[r["image_id"] for r in next_manifest["images"]]
    new_hash={r["image_sha256"] for r in next_manifest["images"]}
    train_ids=set(training["train_ids"]+training["calibration_ids"])
    train_hash=set(training["input_images"].values())
    if (len(new_ids)!=500 or len(set(new_ids))!=500 or len(new_hash)!=500
        or new_ids!=fp["validation_image_ids"] or fp["annotation_sha256"]!=next_manifest["subset_annotation_sha256"]
        or next_manifest.get("selection_offset")!=500 or past_ids & set(new_ids)
        or past_hash & new_hash or train_ids & set(new_ids) or train_hash & new_hash):
        raise ValueError("invalid/different next cohort or image leakage")
    modes=[v for r in (fp,ema,envelope) for v in r["modes"].values()]
    if len({v["input_digest_sha256"] for v in modes})!=1:
        raise ValueError("different actual preprocessed input bytes")
    for run in (ema,envelope):
        for name, mode in run["modes"].items():
            if mode["observed_calibration_ids"]!=training["calibration_ids"]:
                raise ValueError("observed calibration IDs mismatch")
            if sum(mode["tile_histogram"].values())!=500*84:
                raise ValueError("missing activation tile(s)")
            for layer in mode["activation_ranges"]["levels"].values():
                if layer["batches"]!=len(training["calibration_ids"]) or not layer["frozen"]:
                    raise ValueError("incomplete calibration")
        a=run["modes"]["adaptive_learned"]
        b=run["modes"]["adaptive_learned_shuffled"]
        if (a["activation_ranges"]["range_vectors_sha256"]!=b["activation_ranges"]["range_vectors_sha256"]
            or a["tile_histogram"]!=b["tile_histogram"]
            or a["bit_diagnostics"]["element_mean_bits"]!=b["bit_diagnostics"]["element_mean_bits"]):
            raise ValueError("learned/shuffled ranges or budget differ")
    effects={}
    for name in sorted(MODES):
        a,b=ema["modes"][name],envelope["modes"][name]
        effects[name]=dict(AP50_gain_pp=100*(b["official"]["AP50"]-a["official"]["AP50"]),
                           AP50_95_gain_pp=100*(b["official"]["AP"]-a["official"]["AP"]),
                           element_bits_change=b["bit_diagnostics"]["element_mean_bits"]-a["bit_diagnostics"]["element_mean_bits"])
    return dict(fp32=fp, original_ema=ema, static_envelope=envelope, effects=effects,
                disjointness=dict(previous_count=len(prior_manifest["images"]),next_count=len(new_ids),
                                  prior_id_overlap=0,prior_hash_overlap=0,train_cal_id_overlap=0,train_cal_hash_overlap=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp32",type=Path,required=True)
    p.add_argument("--ema",type=Path,nargs="+",required=True)
    p.add_argument("--envelope",type=Path,nargs="+",required=True)
    p.add_argument("--prior-manifest",type=Path,required=True)
    p.add_argument("--next-manifest",type=Path,required=True)
    p.add_argument("--training",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    def read(path): return json.loads(path.read_text())
    payload=compare(read(args.fp32),merge_runs([read(x) for x in args.ema]),
                    merge_runs([read(x) for x in args.envelope]),read(args.prior_manifest),
                    read(args.next_manifest),read(args.training))
    payload["provenance_hashes"]={k:hashlib.sha256(path.read_bytes()).hexdigest()
                                  for k,path in [("prior_manifest",args.prior_manifest),
                                                ("next_manifest",args.next_manifest),("training",args.training)]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+"\n")


if __name__=="__main__":
    main()
