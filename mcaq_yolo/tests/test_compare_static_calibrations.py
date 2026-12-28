import copy
import pytest
from mcaq_yolo.scripts.compare_static_calibrations import compare, MODES
from mcaq_yolo.scripts.merge_pretrained_runs import REQUIRED


def test_next_cohort_compare_checks_hash_leakage_and_range_budget():
    ids=list(range(1000,1500))
    cal=list(range(16))
    new={"selection_offset":500,"subset_annotation_sha256":"anno",
         "images":[{"image_id":i,"image_sha256":str(i)} for i in ids]}
    old={"images":[{"image_id":i,"image_sha256":str(i)} for i in range(500,1000)]}
    training=dict(mapper_sha256="mapper",checkpoint_sha256="weights",
                  calibration_ids=cal,train_ids=list(range(16,48)),
                  input_images={str(i):str(i) for i in range(48)})
    common={k:None for k in REQUIRED}
    common.update(checkpoint_sha256="weights",annotation_sha256="anno",calibration_image_ids=cal,validation_image_ids=ids)
    mode=dict(input_digest_sha256="same",observed_calibration_ids=cal,tile_histogram={"4":42000},
              activation_ranges={"range_vectors_sha256":"range","levels":{"4":{"batches":16,"frozen":True}}},
              bit_diagnostics={"element_mean_bits":4.},official={"AP50":.5,"AP":.3})
    fp=dict(common,activation_calibration="ema",modes={"direct_fp32":mode})
    ema=dict(common,activation_calibration="ema",learned_mapper_sha256="mapper",modes={k:copy.deepcopy(mode) for k in MODES})
    envelope=dict(copy.deepcopy(ema),activation_calibration="envelope")
    assert compare(fp,ema,envelope,old,new,training)["effects"]["uniform4"]["AP50_gain_pp"]==0.
    altered=copy.deepcopy(new)
    altered["images"][0]["image_sha256"]=old["images"][0]["image_sha256"]
    with pytest.raises(ValueError,match="leakage"):
        compare(fp,ema,envelope,old,altered,training)
    envelope["modes"]["adaptive_learned_shuffled"]["activation_ranges"]["range_vectors_sha256"]="other"
    with pytest.raises(ValueError,match="budget"):
        compare(fp,ema,envelope,old,new,training)
