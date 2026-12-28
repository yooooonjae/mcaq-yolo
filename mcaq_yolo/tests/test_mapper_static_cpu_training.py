import pytest
import torch
from mcaq_yolo.scripts.train_mapper_static_cpu import foreground_task_loss,budgets,split_ids


def test_task_loss_is_zero_for_same_logits_and_grad_reaches_boxes_scores():
    torch.manual_seed(42)
    teacher={"boxes":torch.randn(1,64,110),"scores":torch.randn(1,80,110)}
    same,_=foreground_task_loss(teacher,teacher)
    assert same==pytest.approx(0.,abs=1e-6)
    student={k:(v+torch.randn_like(v)*.2).requires_grad_() for k,v in teacher.items()}
    loss,parts=foreground_task_loss(student,teacher)
    assert set(parts)=={"dfl","fg_class","bg_class"}
    loss.backward()
    assert all(z.grad is not None and z.grad.abs().sum()>0 for z in student.values())
    assert all(z.grad is None for z in teacher.values())


def test_dual_budgets_distinct_and_differentiable():
    b1=torch.full((1,2,2),3.,requires_grad=True)
    b2=torch.full((1,1,1),5.,requires_grad=True)
    mean,elem=budgets({"bit_map":[b1,b2],"quantized_features":[torch.zeros(1,4,4,4),torch.zeros(1,4,2,2)]})
    assert mean.item()==4
    assert elem.item()==pytest.approx(3.4)
    (mean+elem).backward()
    assert b1.grad is not None and b2.grad is not None


def test_disjoint_train_only_all_splits():
    a,b,c=split_ids(list(range(128)))
    assert list(map(len,(a,b,c)))==[16,80,32]
    assert not (set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
    with pytest.raises(ValueError):split_ids([0]*128)
