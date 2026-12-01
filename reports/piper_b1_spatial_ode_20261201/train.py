"""Run the archived B1 training schedule with the spatial-policy objective."""

from pathlib import Path
import sys

import numpy as np
import torch

from prepare import MANIFEST, TRAINER, digest, read, write


EXTRA_LOSSES = ('tcp', 'critical', 'overhead', 'height', 'visible')


def configure(work, output):
    base = work / 'offline_diagnostics/b1_ode_lerobot_20261123'
    archived = base / 'code/train_task.py'
    coverage = read(output / 'coverage.json')
    assert digest(archived) == TRAINER
    assert digest(base / 'selection.json') == MANIFEST
    assert digest(output / 'supervision.npz') == coverage['supervision_sha256']
    sys.path.insert(0, str(archived.parent))
    import train_task
    from spatial_policy import build_spatial_policy

    class SupervisedFrames(train_task.TrainingFrames):
        def __init__(self, path, task):
            super().__init__(path, task)
            with np.load(output / 'supervision.npz', allow_pickle=False) as archive:
                self.labels = {k: torch.as_tensor(archive[k], device='cuda') for k in archive.files}
            assert all(item.shape[0] == self.n for item in self.labels.values())

        def batch(self, idx):
            data = super().batch(idx)
            hist = (idx[:, None] + self.history).maximum(self.start[idx, None])
            current = self.labels['critical_axis'][idx]
            data['spatial'] = {k: self.labels[k][hist] for k in (
                'overhead_uv', 'overhead_valid', 'wrist_gap', 'wrist_valid', 'wrist_reviewed')}
            data['spatial'].update(critical_axis=current, critical_valid=current.abs().any(-1),
                                   future_valid=(idx[:, None] + self.future <= self.end[idx, None]))
            return data

    def build(stats, cfg):
        cfg['spatial_variant'] = 'B1 spatial vision and TCP loss v1'
        cfg['flange_tip_mm'] = coverage['flange_tip_mm']
        cfg['spatial_supervision_sha256'] = coverage['supervision_sha256']
        return build_spatial_policy(stats, cfg)

    return base, archived, SupervisedFrames, build


def smoke(work, output):
    base, _, frames_type, build = configure(work, output)
    from fit_gripper import flange
    from spatial_policy import tcp_mm

    frames = frames_type(base / 'ode_cache', 'B1')
    original = read(base / 'run/protocol.json')['config']
    before_cuda_rng = torch.cuda.get_rng_state()
    model = build(frames.stats, original).to(device='cuda', memory_format=torch.channels_last).train()
    assert torch.equal(torch.cuda.get_rng_state(), before_cuda_rng)
    candidates = frames.labels['wrist_valid'] & frames.labels['overhead_valid'][:, 0]
    jaw = frames.labels['overhead_valid'][:, 1].nonzero().flatten()
    elbow = frames.labels['critical_axis'].abs().any(-1).nonzero().flatten()
    idx = torch.cat([candidates.nonzero().flatten()[::10][:12], jaw[:8], elbow[::10][:12]])
    assert len(idx) >= 24
    state = frames.x['state'][idx]
    transform = flange(np.rad2deg(state[:, :6].cpu().numpy().astype(np.float64)))
    reference = transform[:, :3, 3] + transform[:, :3, :3] @ model.flange_tip.cpu().numpy()
    fk_error = np.max(np.abs(tcp_mm(state, model.flange_tip).cpu().numpy() - reference))
    assert fk_error < .001, fk_error
    sample = frames.batch(idx)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        terms = model.loss_terms(sample)
    terms['total'].backward()
    # The original vector field starts with a zero output projection. Exercise
    # its condition gradient after one disposable update on this smoke model.
    first_losses = {k: float(v.detach()) for k, v in terms.items()}
    probe = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001, fused=True)
    probe.step()
    probe.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        terms = model.loss_terms(sample)
    (terms['path'] + terms['tcp'] + terms['critical']).backward()
    gradients = {key: float(param.grad.norm()) for key, param in model.named_parameters()
                 if key in ('keypoints_fine.weight', 'keypoints_context.weight', 'wrist_geometry.0.weight',
                            'geometry_condition.weight', 'obs_encoder.key_model_map.overhead.conv1.weight',
                            'obs_encoder.key_model_map.wrist.conv1.weight')}
    assert len(gradients) == 6 and all(np.isfinite(v) and v > 0 for v in gradients.values()), gradients
    model.eval()
    with torch.inference_mode():
        anchor = sample['action'][:, 7]
        trajectory = model.predict_action(sample['obs'], a0=anchor, eps=torch.zeros_like(anchor))['action']
    assert trajectory.shape == (len(idx), 8, 7) and torch.isfinite(trajectory).all()
    out = dict(fk_max_abs_error_mm=float(fk_error), batch_size=len(idx), geometry_init_preserves_cuda_rng=True,
               action_loss_gradients=gradients,
               smoke_losses=first_losses)
    write(output / 'preflight.json', out)
    print('SPATIAL_PREFLIGHT_OK', out, flush=True)


def train(work, output):
    base, archived, frames_type, build = configure(work, output)
    assert (output / 'preflight.json').is_file()
    # Instrument the frozen trainer without copying its scheduler, EMA or optimizer.
    # Each replacement is guarded by the source hash and an exact occurrence count.
    names = ('total', 'path', 'diversity', *EXTRA_LOSSES)
    modifications = (
        ('from ode_policy_adapter import build_policy', ''),
        ('frames = TrainingFrames(data, task)', 'frames = SupervisedFrames(data, task)'),
        ('sums=torch.zeros(3,device="cuda")', f'sums=torch.zeros({len(names)},device="cuda")'),
        ('for k in ("total","path","diversity")', f'for k in {names!r}'),
        ('seconds=round(time.monotonic()-tick,2))',
         f'seconds=round(time.monotonic()-tick,2), auxiliary=dict(zip({EXTRA_LOSSES!r}, vals[3:])))'),
    )
    source = archived.read_text()
    for original, replacement in modifications:
        assert source.count(original) == 1, original
        source = source.replace(original, replacement)
    scope = dict(__name__='archived_b1_spatial_trainer', build_policy=build, SupervisedFrames=frames_type)
    exec(compile(source, str(archived), 'exec'), scope)
    scope['main'](base / 'ode_cache', output / 'run', 'B1')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    destination = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'offline_diagnostics/b1_spatial_ablation_20261121_2034'))
    {'smoke': smoke, 'train': train}[sys.argv[2]](root, destination)
