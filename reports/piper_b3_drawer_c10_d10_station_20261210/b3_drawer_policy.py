"""Load B3's selected EMA and decode eight relative tool poses using current feedback."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from catalog import digest


@torch.inference_mode()
def local_actions(model, images, feedback, *, use_state):
    device=model.state_center.device
    frames=torch.as_tensor(np.ascontiguousarray(images),device=device)
    b=len(frames)
    indices=torch.arange(b*8,device=device).reshape(b,8)
    obs=(model.state_normalized(torch.as_tensor(np.ascontiguousarray(feedback),dtype=torch.float32,device=device))
         if use_state else torch.zeros((b,7),device=device))
    start=torch.zeros((b,6),device=device)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                        enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
        y=model.denormalize(model(frames.flatten(0,1),indices,obs,start))
    return y.float().cpu().numpy().astype(np.float64)


def predict(model, images, feedback, previous, *, use_state):
    from i1_eef_ik import solve
    actions=local_actions(model,images,feedback,use_state=use_state)
    for raw, measured in zip(actions,feedback):
        raw[:,:6]=solve(np.asarray(measured[:6],dtype=float),raw[:,:6])
    return actions


def load(profile, device, work):
    from functools import partial
    root=Path(work).parent/'offline_diagnostics'
    definition=root/'i1_ode_v3_bc_20261207/code/model.py'
    checkpoint=Path(work)/profile['checkpoint']
    metadata=Path(work)/profile['dataset']/'metadata.json'
    for path,field in ((checkpoint,'sha256'),(metadata,'metadata_sha256'),(definition,'model_sha256')):
        if digest(path)!=profile[field]:
            raise ValueError('B3 文件指纹不匹配：'+path.name)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    protocol=saved['protocol']
    use_state=profile['group']=='C'
    expected='full' if use_state else 'none'
    if ((protocol['task'],protocol['observation_mode'],saved['group'],saved['epoch'],saved['steps'])
            != ('B3',expected,profile['group'],profile['epoch'],profile['updates'])
            or protocol['indices']['metadata.json']!=profile['metadata_sha256']
            or protocol['frozen']['model.py']!=profile['model_sha256']):
        raise ValueError('B3 权重与训练协议不匹配')
    meta=json.loads(metadata.read_bytes())
    if meta['camera_order']!=['overhead','wrist'] or (meta['history'],meta['horizon'])!=(8,8):
        raise ValueError('B3 缓存输入格式不匹配')
    spec=importlib.util.spec_from_file_location('_b3_drawer_ode',definition)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.I1Policy(meta)
    for field in ('state_center','state_scale','command_center','command_scale'):
        if not torch.equal(getattr(model,field),saved['ema'][field]):
            raise ValueError('B3 归一化统计不匹配：'+field)
    model.load_state_dict(saved['ema'],strict=True)
    return model.to(device=device,memory_format=torch.channels_last).eval(),partial(predict,use_state=use_state),meta
