import copy
import pytest
from mcaq_yolo.scripts.compare_static_mapper_runs import compare,BASE,TRAINED
from mcaq_yolo.scripts.merge_pretrained_runs import REQUIRED


def test_frozen_state_budget_and_cohort_guards():
    def rows(start,count):return [{"image_id":i,"image_sha256":str(i)} for i in range(start,start+count)]
    manifests=[dict(images=rows(i,500),selection_offset=i-1000,subset_annotation_sha256=str(i)) for i in (1000,1500,2000)]
    split=dict(splits=dict(calibration=rows(0,16),training=rows(16,80),development=rows(96,32)))
    common={k:None for k in REQUIRED}
    common.update(checkpoint_sha256="yolo",validation_image_ids=list(range(2000,2500)),annotation_sha256="2000",
                  calibration_image_ids=list(range(16)),activation_calibration="envelope")
    qmode=dict(input_digest_sha256="x",prediction_sha256="p",bit_diagnostics={"element_mean_bits":4.},
               observed_calibration_ids=list(range(16)),tile_histogram={"4":42000},
               activation_ranges=dict(range_vectors_sha256="r",levels={"4":{"frozen":True,"batches":16}}),
               official={"AP50":.5,"AP":.4})
    fp=dict(qmode,bit_diagnostics={})
    baseline=dict(common,prior_mapper_sha256="prior",modes={k:fp if k=="direct_fp32" else qmode for k in BASE})
    trained=dict(common,learned_mapper_sha256="new",modes={k:copy.deepcopy(qmode) for k in TRAINED})
    t=dict(order_seed=20261228,seed=42,steps=[0]*640,epochs=8,mapper_sha256="new",checkpoint_sha256="yolo",
           calibration_ids=list(range(16)),train_ids=list(range(16,96)),development_ids=list(range(96,128)),
           input_images={str(i):str(i) for i in range(128)},detector_max_abs_change=0.,morphology_max_abs_change=0.,
           quantizer_max_abs_change=0.,mapper_bn_buffer_max_abs_change=0.,mapper_max_abs_change=.01,
           first_step_task_only_gradient_l2=1.,static_training_calibration={"range_vectors_sha256":"r"},
           static_training_range_digest_after="r")
    assert compare(baseline,[(trained,t)],manifests,split,{"mapper_sha256":"prior"})["training_replicates"]==1
    changed=dict(t,detector_max_abs_change=.01)
    with pytest.raises(ValueError,match="frozen"):
        compare(baseline,[(trained,changed)],manifests,split,{"mapper_sha256":"prior"})
    altered=copy.deepcopy(manifests)
    altered[2]["images"][0]["image_sha256"]=altered[1]["images"][0]["image_sha256"]
    with pytest.raises(ValueError,match="leakage"):
        compare(baseline,[(trained,t)],altered,split,{"mapper_sha256":"prior"})
