"""Offline-trained Train50 predictors for the I1 console. No interfaces or command output."""
import numpy as np
import torch
import json
from pathlib import Path

BASE = 'i1_train50_ode_eef_abcd_20261208'
SUBSET = 'I1_20261206_v3_train50_20261208'
SPECS = {'D': (35, 'relative_tool_no_state'), 'A': (15, 'absolute_joint')}

@torch.inference_mode()
def local_actions(model,images):
    """Image-only. The current pose is used exclusively by the decoder."""
    device = model.state_center.device
    frames = torch.as_tensor(np.ascontiguousarray(images),device=device)
    b = len(frames)
    history = torch.arange(b*8,device=device).reshape(b,8)
    obs = torch.zeros((b,7),device=device)
    start = torch.zeros((b,6),device=device)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                        enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
        y = model.denormalize(model(frames.flatten(0,1),history,obs,start))
    return y.float().cpu().numpy().astype(np.float64)

def d35_predict(model,images,state,previous):
    from i1_eef_ik import solve
    y = local_actions(model,images)
    # Every point in the chunk is measured from the SAME image-time tool pose.
    # The console caches the result in absolute joint coordinates as before.
    for i,raw in enumerate(y):
        raw[:,:6] = solve(np.asarray(state[i,:6],dtype=float),raw[:,:6])
    return y

def load(profile,device,work,require,checked,model_module,meta,ck):
    g = profile['group']
    epoch,kind = SPECS[g]
    require(profile['representation']==kind and profile['epoch']==epoch
            and profile['updates']==epoch*321 and ck['epoch']==epoch and ck['group']==g,
            'Train50 组别或轮次与权重不符')
    data=Path(work)/'expert_sets'/SUBSET
    base=Path(work).parent/'offline_diagnostics'/BASE
    plan=ck['protocol']
    require(plan['dataset']==profile['manifest_sha256']
            and plan['original']['model.py']==profile['model_sha256'],
            'Train50 训练协议与模型不匹配')
    pre=json.loads(checked(base/'preflight.json',profile['preflight_sha256']))
    require(pre['protocol']==plan,'Train50 训练元数据与权重不匹配')
    checked(data/'selection.json',profile['manifest_sha256'])
    normal=json.loads(checked(data/'normalization.json',profile['normalization_sha256']))
    meta.update(normal)
    if g=='D':
        meta['command_center'][:6]=[0.]*6
        meta['command_scale'][:6]=pre['scale']
    model=model_module.I1Policy(meta)
    for k in ('state_center','state_scale','command_center','command_scale'):
        require(torch.equal(getattr(model,k),ck['ema'][k]),'Train50 归一化不匹配 '+k)
    model.load_state_dict(ck['ema'],strict=True)
    return model.to(device=device,memory_format=torch.channels_last).eval(), (d35_predict if g=='D' else model_module.predict_raw),meta
