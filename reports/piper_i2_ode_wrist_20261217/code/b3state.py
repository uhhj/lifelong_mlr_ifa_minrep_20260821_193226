"""Apply each observation treatment to the existing relative-tool training code."""
import os
import torch

MODE=os.environ.get("B3_STATE_MODE","full")
if MODE not in ("full","noise","zero","none"):
    raise ValueError(MODE)
TRAIN_GROUP="D" if MODE=="none" else "C"

DETAILS={
    "full":"Normalized measured six joints and jaw aperture",
    "noise":"Train-only I1 iid Gaussian joint noise, sigma 0.22 deg, clipped at ±0.60 deg",
    "zero":"Train-only I1 whole six-joint vector dropout with p=0.10; jaw stays visible",
    "none":"Both arm and gripper heads receive zero numeric observation in training and evaluation",
}


def wire(base, train):
    if MODE in ("full","none"):
        return
    const=base.conditions
    epoch_pass=base.pass_epoch
    rng=None

    def condition(model, group, q, previous, noise=None, drop=None):
        if noise is None:
            return const(model,group,q,previous)
        return train.normalize_observation(model,q,MODE,rng),torch.zeros_like(q[:,:6]).contiguous()

    def run_epoch(model, ema, opt, dataset, table, group, epoch, dest, expected, smoke=False):
        nonlocal rng
        rng=torch.Generator(device=model.state_center.device).manual_seed(96000+train.SEED+epoch)
        return epoch_pass(model,ema,opt,dataset,table,group,epoch,dest,expected,smoke)

    base.conditions=condition
    base.pass_epoch=run_epoch


def augment_check(base, model, q, prev):
    """Use the same I1 operation as training on a separate, seeded probe."""
    if MODE not in ("noise","zero"):
        return {"mode":MODE}
    device=q.device
    sample=q.repeat(64,1)
    generator=torch.Generator(device=device).manual_seed(5811)
    obs=base.normalize_observation(model,sample,MODE,generator)
    normal=model.state_normalized(sample)
    assert torch.equal(obs[:,6],normal[:,6])
    if MODE=="noise":
        noise=(obs[:,:6]-normal[:,:6])*model.state_scale[:6]
        largest=torch.rad2deg(noise.abs().max()).item()
        assert 0.4<=largest<=0.601 and torch.count_nonzero(noise)==noise.numel()
        return {"mode":MODE,"largest_noise_deg":largest}
    dropped=(obs[:,:6]==0).all(1)
    assert 0<int(dropped.sum())<len(sample)
    assert torch.equal(obs[~dropped],normal[~dropped])
    return {"mode":MODE,"zeroed":int(dropped.sum()),"samples":len(sample)}
