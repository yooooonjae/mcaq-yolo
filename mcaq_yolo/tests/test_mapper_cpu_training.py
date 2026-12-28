import pytest
import torch
from torch import nn

from mcaq_yolo.scripts.train_mapper_cpu import split_indices, freeze_except_mapper, grad_norm


def test_split_and_freeze_roles():
    assert split_indices([3,4,7,9],2,2)==([3,4],[7,9])
    with pytest.raises(ValueError):
        split_indices([3,3,7,9],2,2)

    wrapper=nn.Module()
    wrapper.model=nn.Sequential(nn.Linear(2,2),nn.BatchNorm1d(2))
    wrapper.bit_mapper=nn.Sequential(nn.Linear(2,2),nn.BatchNorm1d(2))
    wrapper.complexity_analyzer=nn.Linear(2,2)
    wrapper.quantizers=nn.Linear(2,2)
    freeze_except_mapper(wrapper)
    assert wrapper.training
    assert not any(module.training for module in wrapper.modules() if module is not wrapper)
    assert all(p.requires_grad for p in wrapper.bit_mapper.parameters())
    assert all(not p.requires_grad for p in list(wrapper.model.parameters())+
               list(wrapper.complexity_analyzer.parameters())+list(wrapper.quantizers.parameters()))
    x=torch.ones(2,2)
    y=wrapper.model(wrapper.bit_mapper(x)).square().mean()
    g=torch.autograd.grad(y,list(wrapper.bit_mapper.parameters()))
    assert grad_norm(g)>0
