"""Create an isolated, source-hash-pinned experiment from the archived 74-demo run."""
import argparse
import hashlib
from pathlib import Path


def read_checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch: {path.name}")
    return raw.decode()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one match: {old[:60]}")
    return source.replace(old, new)


# Pixels in the original 128-square archive. This rectangular region includes
# the three dishes and the manipulation surface across the training episodes.
ROI = (0, 30, 120, 122)

CROP_METHOD = '''
    def _crop(self, image, name):
        transform = self.obs_encoder.key_transform_map[name]
        crop = transform[1]
        if name == "overhead":
            x0, y0, x1, y1 = self.workspace_roi
            image = F.interpolate(image[:, :, y0:y1, x0:x1], size=(128,128),
                                  mode="bilinear", align_corners=False)
        h, w = image.shape[-2:]
        ch, cw = crop.crop_height, crop.crop_width
        history = self.n_obs_steps
        if len(image) % history:
            raise ValueError("Incomplete camera history")
        n = len(image) // history
        if self.training:
            x = torch.randint(0, w-cw+1, (n,), device=image.device)
            y = torch.randint(0, h-ch+1, (n,), device=image.device)
        else:
            x = torch.full((n,), (w-cw)//2, device=image.device)
            y = torch.full((n,), (h-ch)//2, device=image.device)
        x, y = x.repeat_interleave(history), y.repeat_interleave(history)
        rows = y[:,None,None] + torch.arange(ch,device=image.device)[None,:,None]
        cols = x[:,None,None] + torch.arange(cw,device=image.device)[None,None,:]
        frame = torch.arange(len(image),device=image.device)[:,None,None]
        pixels = image.permute(0,2,3,1)[frame,rows,cols].permute(0,3,1,2)
        return transform[2](pixels), torch.stack((x,y),-1)

    def predict_action(self, obs_dict, a0=None, eps=None, eps_center=True):
        return super().predict_action(obs_dict, a0=obs_dict["agent_pos"][:, -1],
                                      eps=eps, eps_center=eps_center)
'''


def prepare(work, dest):
    base = work/'offline_diagnostics/b1_spatial74_20261202'
    if base.resolve() == dest.resolve():
        raise ValueError("Candidate requires an independent output directory")
    dest.mkdir(exist_ok=True, parents=True)
    for name in ('manifest.json', 'coverage.json', 'supervision.npz', 'ode_cache', 'code', 'prepare.py'):
        path = dest/name
        if path.exists():
            assert path.resolve() == (base/name).resolve()
        else:
            path.symlink_to(base/name)
    policy = read_checked(base/'spatial74_policy.py',
        'e39ab68703d9b1dfa1c7f96ff3ac12acfc068dd98dd2ae01b03d5907ffbcf7b4')
    a, b = policy.index('    def _crop'), policy.index('    def encode_spatial')
    policy = policy[:a] + CROP_METHOD + '\n' + policy[b:]
    policy = replace_once(policy, 'normalize(obs["agent_pos"])', 'normalize(obs["agent_pos"][:, -1:])')
    policy = replace_once(policy, 'batch, history = state.shape[:2]', 'batch, history = obs["overhead"].shape[:2]')
    policy = replace_once(policy, 'torch.zeros_like(state).flatten(0, 1)',
                          'state.new_zeros((batch * history, state.shape[-1]))')
    # Return the heatmap coordinates to the original 128-square training label
    # frame with the same half-pixel transform as align_corners=False.
    policy = replace_once(policy, 'probability = logits.softmax(-1)', '''x0, y0, x1, y1 = self.workspace_roi
                scale = grid.new_tensor([x1-x0, y1-y0]) / 128.
                grid = (grid + .5) * scale + grid.new_tensor([x0,y0]) - .5
                probability = logits.softmax(-1)''')
    policy = replace_once(policy, 'initial = commands[:, start]',
                          'initial = self.normalizer["action"].normalize(batch["obs"]["agent_pos"][:, -1])')
    policy = replace_once(policy, 'model.__class__ = SpatialB1',
                          f'model.__class__ = SpatialB1\n    model.workspace_roi = {ROI!r}')
    (dest/'spatial74_policy.py').write_text(policy)
    trainer = read_checked(base/'train74.py','d6500732bb32ff9e2370d6e4aa37272a44606cf532acd5336a230eaba805dd78')
    trainer = replace_once(trainer,'data = super().batch(idx)', '''data = super().batch(idx)
            data["obs"]["agent_pos"] = data["obs"]["agent_pos"][:, -1:]''')
    trainer = replace_once(trainer,'B1 spatial vision and TCP loss v1','B1 measured-state anchor, shared temporal crop and fixed workspace ROI')
    (dest/'train74.py').write_text(trainer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    prepare(args.work, args.dest)
