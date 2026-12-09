"""Load the B1 image-only relative-tool ODE weights and training normalization."""
import importlib.util
import json
from pathlib import Path

import torch

from catalog import digest
from i1_train50 import d35_predict


def load(profile, device, work):
    parent = Path(work).parent / 'offline_diagnostics'
    run = parent / 'b1_d_train50_20261209'
    checkpoint_path = Path(work) / profile['checkpoint']
    metadata_path = run / 'cache/metadata.json'
    definition = parent / 'i1_ode_v3_bc_20261207/code/model.py'
    if (digest(checkpoint_path) != profile['sha256'] or
            digest(metadata_path) != profile['metadata_sha256'] or
            digest(definition) != profile['model_sha256']):
        raise ValueError('B1 D25 权重、训练归一化或模型定义指纹不匹配')
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    plan = saved['protocol']
    if (plan['task'], saved['group'], saved['epoch'], saved['steps']) != (
            profile['task'], profile['group'], profile['epoch'], profile['updates']):
        raise ValueError('B1 D25 权重与注册的训练轮次不匹配')
    metadata = json.loads(metadata_path.read_bytes())
    if (plan['indices']['metadata.json'] != profile['metadata_sha256'] or
            plan['frozen']['model.py'] != profile['model_sha256'] or
            metadata['camera_order'] != ['overhead', 'wrist'] or
            [metadata[k] for k in ('history', 'horizon')] != [8, 8]):
        raise ValueError('B1 D25 训练输入与权重协议不符')
    spec = importlib.util.spec_from_file_location('_b1d25_ode_model', definition)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.I1Policy(metadata)
    for name in ('state_center', 'state_scale', 'command_center', 'command_scale'):
        if not torch.equal(getattr(model, name), saved['ema'][name]):
            raise ValueError('B1 D25 归一化不一致 ' + name)
    model.load_state_dict(saved['ema'], strict=True)
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    return model, d35_predict, metadata

