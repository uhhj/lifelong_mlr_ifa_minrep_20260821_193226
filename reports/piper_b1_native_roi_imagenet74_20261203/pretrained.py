"""Initialize both GroupNorm ResNet-18s from official ImageNet-1K V1 parameters."""
from hashlib import sha256
from pathlib import Path
import torch
from torchvision.models import ResNet18_Weights

WEIGHTS_SHA256='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'


def initialize_views(model):
    url=ResNet18_Weights.IMAGENET1K_V1.url
    assert url=='https://download.pytorch.org/models/resnet18-f37072fd.pth'
    path=Path(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[-1]
    assert sha256(path.read_bytes()).hexdigest()==WEIGHTS_SHA256
    official=torch.load(path,map_location='cpu',weights_only=True)
    for view in ('overhead','wrist'):
        branch=model.obs_encoder.key_model_map[view]
        params=branch.state_dict()
        assert len(params)==60
        omit=set(official)-set(params)
        assert all(k.startswith('fc.') or k.endswith(('running_mean','running_var','num_batches_tracked')) for k in omit)
        branch.load_state_dict({k:official[k] for k in params},strict=True)
        assert all(torch.equal(v,official[k]) and v.requires_grad for k,v in branch.named_parameters())
    assert model.obs_encoder.key_model_map['overhead'].conv1.weight.data_ptr()!=model.obs_encoder.key_model_map['wrist'].conv1.weight.data_ptr()
