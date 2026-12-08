"""Offline I1 ODE adapter. Only the numerical aperture path into the arm is changed.
The original image history and measured state remain connected to the gripper.
All angles are radians. The velocity estimate is causal and measured in rad/s.
"""
import numpy as np
import torch

def arm_observation(model, z, feedback, kind, fit):
    # Use the same per-image features as the frozen original. No access to future images.
    state = model.state_normalized(feedback)
    if kind == 'original':
        return state
    if kind == 'visual':
        coef = torch.as_tensor(fit['coef'],device=z.device,dtype=torch.float32)
        features = torch.cat([z.float(),state[:, :6]],dim=1)
        aperture = (features * coef[:-1]).sum(1) + coef[-1]
    else:
        aperture = torch.full_like(feedback[:,6],float(fit[kind]))
    arm_state = state.clone()
    arm_state[:,6] = (aperture - model.state_center[6]) / model.state_scale[6]
    return arm_state

def velocity(q, stamps):
    # Last available three intervals in this contiguous segment, timestamps in seconds.
    return (q[-1,:6]-q[-4,:6]) / (stamps[-1]-stamps[-4])

def solve(model, z, q, previous, vel, config, fit, first=False):
    kind, beta, use_lag = config
    raw = model.state_normalized(q)
    arm = arm_observation(model,z,q,kind,fit)
    origin = previous[:,:6]
    if not first and beta:
        estimate = q[:,:6]
        if use_lag:
            estimate = estimate + vel * torch.as_tensor(fit['tau'],device=z.device,dtype=q.dtype)
        origin = origin + beta * (estimate-origin)
    c,s = model.command_center[:6],model.command_scale[:6]
    traj = model.integrate((origin-c)/s,arm,z) * s + c
    if not first and beta:
        # Carry the previous target at the seam and transfer the residual smoothly over 8 slots.
        u = torch.arange(8,device=z.device,dtype=q.dtype)/7.
        decay = 1. - u*u*(3.-2.*u)
        traj = traj + (previous[:,:6]-origin)[:,None,:]*decay[None,:,None]
    jaw = model.gripper(torch.cat([z,raw],dim=1)).float()
    return traj, jaw*model.command_scale[6]+model.command_center[6]
