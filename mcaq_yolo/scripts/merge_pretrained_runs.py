"""Merge independent evaluation arms only when their provenance matches."""
import argparse
import json
from pathlib import Path

REQUIRED = ("checkpoint_sha256","annotation_sha256","calibration_image_ids",
            "validation_image_ids","settings","seed","source_annotation_count","versions")


def merge_runs(runs):
    if not runs:
        raise ValueError("missing evaluation runs")
    merged={k:runs[0][k] for k in REQUIRED}
    merged["modes"]={}
    merged["activation_calibration"]=runs[0].get("activation_calibration","ema")
    threads={}
    model_hash=None
    prior_hash=None
    for run in runs:
        if (any(run[k]!=merged[k] for k in REQUIRED) or
                run.get("activation_calibration","ema")!=merged["activation_calibration"]):
            raise ValueError("incompatible checkpoint, dataset, settings or version")
        if "learned_mapper_sha256" in run:
            h=run["learned_mapper_sha256"]
            if model_hash is not None and h!=model_hash:
                raise ValueError("different learned mapper checkpoints")
            model_hash=h
        if "prior_mapper_sha256" in run:
            h=run["prior_mapper_sha256"]
            if prior_hash is not None and h!=prior_hash:
                raise ValueError("different prior mapper checkpoints")
            prior_hash=h
        for name,mode in run["modes"].items():
            if name in merged["modes"]:
                raise ValueError("duplicate comparison arm")
            if mode["bit_diagnostics"] and mode["observed_calibration_ids"]!=merged["calibration_image_ids"]:
                raise ValueError("calibration mismatch")
            merged["modes"][name]=mode
            threads[name]=run["threads"]
    if len({m["input_digest_sha256"] for m in merged["modes"].values()})!=1:
        raise ValueError("different preprocessed evaluation images")
    if model_hash is not None:
        merged["learned_mapper_sha256"]=model_hash
    if prior_hash is not None:
        merged["prior_mapper_sha256"]=prior_hash
    merged["threads_by_mode"]=threads
    for name, mode in merged["modes"].items():
        if name.endswith("_shuffled"):
            ref=merged["modes"].get(name.removesuffix("_shuffled"))
            if ref is None:
                raise ValueError("missing adaptive counterpart")
            a,b=ref["bit_diagnostics"],mode["bit_diagnostics"]
            if (a["element_mean_bits"]!=b["element_mean_bits"] or
                a["policy_mean_bits"]!=b["policy_mean_bits"] or
                any(a["levels"][k]["histogram"]!=b["levels"][k]["histogram"]
                    for k in a["levels"])):
                raise ValueError("shuffled arm budget not matched")
    return merged


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    merged=merge_runs([json.loads(path.read_text()) for path in args.runs])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(merged,indent=2)+"\n")


if __name__=="__main__":
    main()
