"""Train an independent B1 jaw head on the immutable original ODE features."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
MANIFEST = "130b51e723fe9839ed6986f0d9bcc7b8035e49ffe103cd8847b837607e1227b9"
ARM = "2e14ef23b141c697f0ffc201bea42650b02569601d7fadf6f08b5a1204c7aa20"
SEED = 42
EPOCHS = 30
BATCH = 128


def read(path):
    return json.loads(path.read_bytes())


def write(name, content):
    path = HERE / name
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(content, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in zip(bounds[::2], bounds[1::2]) if b-a >= 3]


def onset(width, spacing, last_stable, arrival, sign):
    """Backtrack a confirmed plateau change to its first sustained departure."""
    previous = min(arrival-1, last_stable-1)
    low = max(5, previous-28)
    for t in range(low, arrival + 1):
        if np.any((spacing[t-5:t+2] <= 0) | (spacing[t-5:t+2] > 70_000_000)):
            continue
        if not np.isfinite(width[t-5:arrival+3]).all():
            continue
        baseline = np.median(width[t-5:t])
        drift = sign * (width[t:arrival+3] - baseline)
        # Require three samples of movement and no sustained return to the old level.
        if len(drift) < 3 or drift[0] < .8 or np.min(drift[:3]) < .8 or drift[2] < 2:
            continue
        stop = width[t:arrival]
        flat = len(stop)>=5 and np.any(np.ptp(np.lib.stride_tricks.sliding_window_view(stop,5),axis=1)<=.45)
        if not flat and not runs(drift < .5):
            return t
    return None


def labels(width, stamps):
    v = np.asarray(width, dtype=float)
    dt = np.diff(stamps)
    usable = np.isfinite(v)
    closed = runs(usable & (v <= 49))
    opened = runs(usable & (v > 55))
    y = np.full(len(v), -1, dtype=np.int8)
    if not closed:
        return y, dict(close=None, release=None, confirmed_close=None, confirmed_open=None, cross55=None)
    lo, hi = max(closed, key=lambda p: (p[1]-p[0], -p[0]))
    pre = [p for p in opened if p[1] <= lo]
    post = [p for p in opened if p[0] >= hi]
    c = onset(v, dt, pre[-1][1], lo, -1) if pre else None
    end = post[0][0] if post else None
    release = onset(v, dt, hi, end, 1) if end is not None else None
    if c is not None:
        y[:c] = 0
    elif pre:
        y[:pre[-1][1]] = 0
    if release is not None and release <= lo:
        release = None
    y[c if c is not None else lo : release if release is not None else hi] = 1
    if end is not None:
        y[release if release is not None else end:] = 0
    y[~usable] = -1
    crosses = np.flatnonzero((v[:-1]>55)&(v[1:]<=55)) + 1
    return y, dict(close=c, release=release, confirmed_close=lo, confirmed_open=end,
                   cross55=int(crosses[0]) if len(crosses) else None)


class GripHead(nn.Sequential):
    def __init__(self, inputs):
        super().__init__(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 8))


def stack_features(model, image_features, state, windows):
    condition = model.cond_net(image_features[windows].flatten(1))
    normalized = model.normalizer["agent_pos"].normalize(state[windows]).flatten(1)
    return torch.cat((condition, normalized), dim=1)


def feature_frame(model, overhead, wrist, state):
    q = model.normalizer["agent_pos"].normalize(state)
    return model.obs_encoder(dict(overhead=overhead, wrist=wrist,
                                  agent_pos=q if model.cond_use_s else torch.zeros_like(q)))


def archived_inputs():
    sys.path.insert(0, sys.argv[7])
    import inputs
    return inputs


@torch.no_grad()
def training_data(model, cache):
    meta = read(cache/"metadata.json")
    assert meta["manifest_sha256"] == MANIFEST
    assert len(meta["episodes"]) == 50 and meta["rows"] == 9731
    q = torch.from_numpy(np.load(cache/"state.npy")).cuda()
    rgb = [np.load(cache/f"{name}_camera.npy",mmap_mode="r") for name in ("head","wrist")]
    jaw = np.load(cache/"command.npy")[:,6]
    stamps = np.load(cache/"stamps_ns.npy")
    states = []
    for i in range(0,len(q),128):
        pair = [torch.from_numpy(np.array(im[i:i+128])).cuda().float().div_(255) for im in rgb]
        states.append(feature_frame(model,*pair,q[i:i+128]))
    encoded = torch.cat(states)
    xs, ys, summaries = [], [], {}
    for episode in meta["episodes"]:
        lo, hi = episode["start"], episode["stop"]
        j = np.arange(7,hi-lo)
        good = (np.diff(stamps[lo:hi]) > 0) & (np.diff(stamps[lo:hi]) <= 70_000_000)
        j = j[np.lib.stride_tricks.sliding_window_view(good,7).all(axis=1)]
        y, marks = labels(jaw[lo:hi],stamps[lo:hi])
        future = np.minimum(j[:,None]+np.arange(8),hi-lo-1)
        target = y[future].copy()
        for step in range(1,8):
            bad_future = future[:,step] != future[:,step-1]
            okay = np.ones(len(j),dtype=bool)
            okay[bad_future] = good[future[bad_future,step]-1]
            target[~okay,step:] = -1
        history = torch.tensor(lo+j[:,None]+np.arange(-7,1),device="cuda")
        xs.append(stack_features(model,encoded,q,history))
        ys.append(torch.from_numpy(target).cuda())
        summaries[episode["id"]] = dict(**marks, open_frames=int(sum(y==0)), hold_frames=int(sum(y==1)),
                                         masked_frames=int(sum(y<0)), windows=len(j))
    return torch.cat(xs), torch.cat(ys), summaries


def train():
    inp = archived_inputs()
    model, _, _ = inp.init()
    model.requires_grad_(False).eval()
    x,y,label_stats = training_data(model,inp.cache)
    assert not any(p.requires_grad for p in model.parameters())
    assert len(x) == len(y) > 9000
    valid = (y>=0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    head = GripHead(x.shape[1]).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    history = []
    step = 0
    y0 = y.clamp_min(0).float()
    for ep in range(EPOCHS):
        indices = torch.randperm(len(x),device="cuda")
        total, n = 0., 0
        for j in indices.split(BATCH):
            mask = valid[j]
            if not mask.any():
                continue
            logit = head(x[j])
            loss = nn.functional.binary_cross_entropy_with_logits(logit[mask],y0[j][mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            count = int(mask.sum())
            n += count
            total += float(loss.detach())*count
        history.append(dict(epoch=ep+1,bce=total/n,labels=n))
    payload = dict(head=head.cpu().state_dict(),input_dim=x.shape[1],manifest=MANIFEST,arm_checkpoint=ARM,
                   epochs=EPOCHS,seed=SEED,weights_trained=sum(p.numel() for p in head.parameters()))
    temp = HERE/"head.partial"
    torch.save(payload,temp)
    temp.replace(HERE/"gripper_head.pt")
    write("training.json",dict(labels=label_stats,window_count=len(x),supervision_slots=int(valid.sum()),steps=step,
                               history=history,batch=BATCH,head_sha256=sha(HERE/"gripper_head.pt"),
                               **{k:v for k,v in payload.items() if k!="head"}))
    print("HEAD_FINISHED", len(x), step, history[-1]["bce"], flush=True)


if __name__=="__main__":
    train()
