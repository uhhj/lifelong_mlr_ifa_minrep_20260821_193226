"""Offline B1 adaptation with explicit spatial observations and a TCP loss."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ode_policy_adapter import B1ODEPolicy, build_policy
from ode_policy.utils.vision.crop_randomizer import sample_random_image_crops


# PiPER SDK offset DH convention, verified against the archived console FK.
DH = (
    (0., 0., 0., 123.),
    (-172.22, -90., 0., 0.),
    (-102.78, 0., 285.03, 0.),
    (0., 90., -21.98, 250.75),
    (0., -90., 0., 0.),
    (0., 90., 0., 91.),
)


def tcp_mm(joints, tip):
    """Base-frame jaw midpoint, from joint radians and a calibrated flange offset."""
    joints = joints.float()[..., :6]
    x, y, z = tip.to(joints).expand(*joints.shape[:-1], 3).unbind(-1)
    for index, (offset, twist, length, height) in reversed(list(enumerate(DH))):
        theta = joints[..., index] + math.radians(offset)
        c, s = theta.cos(), theta.sin()
        ca, sa = math.cos(math.radians(twist)), math.sin(math.radians(twist))
        across = s * x + c * y
        x, y, z = c * x - s * y + length, ca * across - sa * (z + height), sa * across + ca * (z + height)
    return torch.stack((x, y, z), -1)


def masked_mean(values, mask):
    return torch.where(mask, values, 0.).sum() / mask.sum().clamp(min=1)


class SpatialB1(B1ODEPolicy):
    def _crop(self, image, name):
        transform = self.obs_encoder.key_transform_map[name]
        crop = transform[1]
        if self.training:
            pixels, indices = sample_random_image_crops(
                image, crop.crop_height, crop.crop_width, num_crops=1, pos_enc=False)
            offset = indices[:, 0, :].flip(-1)
            pixels = pixels[:, 0]
        else:
            pixels = crop(image)
            offset = image.new_full((len(image), 2), (image.shape[-1] - crop.crop_width) // 2)
        return transform[2](pixels), offset

    def encode_spatial(self, obs):
        state = self.normalizer["agent_pos"].normalize(obs["agent_pos"])
        batch, history = state.shape[:2]
        pooled = []
        for name in ("overhead", "wrist"):
            image, offset = self._crop(obs[name].flatten(0, 1), name)
            net = self.obs_encoder.key_model_map[name]
            fine = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(image)))))
            spatial = net.layer2(fine)
            late = net.layer4(net.layer3(spatial))
            pooled.append(net.fc(net.avgpool(late).flatten(1)))
            if name == "overhead":
                logits = self.keypoints_fine(fine).float() + F.interpolate(
                    self.keypoints_context(spatial).float(), size=fine.shape[-2:], mode="bilinear", align_corners=False)
                logits = logits.flatten(-2)
                grid = self.keypoint_grid + offset[:, None, :].float()
                probability = logits.softmax(-1)
                points = probability @ grid
                confidence = probability.amax(-1)
            else:
                wrist_features = F.adaptive_avg_pool2d(spatial, (4, 4)).flatten(1)
                gap, visible = self.wrist_geometry(wrist_features).float().unbind(-1)

        relation = (points[:, 0] - points[:, 1]) / 16.
        geometry = torch.cat((relation, confidence, (gap * visible.sigmoid())[:, None], visible.sigmoid()[:, None]), -1)
        features = torch.cat((*pooled, torch.zeros_like(state).flatten(0, 1)), -1).reshape(batch, -1)
        condition = self.cond_net(features) + self.geometry_condition(geometry.reshape(batch, -1))
        output = dict(points=points, gap=gap, visible=visible, logits=logits, grid=grid)
        return condition, self._field_s(state[:, -1]), output

    def _encode(self, observations):
        condition, feedback, _ = self.encode_spatial(observations)
        return condition, feedback

    def loss_terms(self, batch):
        commands = self.normalizer["action"].normalize(batch["action"])
        start = self.n_obs_steps - 1
        length = self.n_action_steps
        initial = commands[:, start]
        target = commands[:, start + 1:start + 1 + length]
        condition, feedback, features = self.encode_spatial(batch["obs"])

        if self.training and self.perturb_prob:
            scale, _ = self._pose_norm()
            use_noise = torch.rand_like(initial[:, :1]) < self.perturb_prob
            noise = torch.randn_like(initial) * initial.new_tensor(self.perturb_std) * scale * use_noise
            decay = self.perturb_decay ** torch.arange(1, length + 1, device=initial.device, dtype=initial.dtype)
            initial = initial + noise
            target = target + noise[:, None] * decay[None, :, None]

        path = self.integrate(initial, feedback, condition, length)
        error = (path.float() - target.float()) / self.vel_scale
        path_loss = error.square().mean()
        rates, log_weights, means, widths = self._side(initial, feedback, condition)
        amplitude = rates.float().cumsum(1) / self.vel_scale + self.spread_min
        detached = amplitude.detach()
        direction = -(detached * error.detach()).sum(1) / detached.square().sum(1)
        means, widths = means.float(), widths.float()
        log_density = (-.5 * ((direction[:, None] - means) / widths).square() - widths.log()).sum(-1)
        diversity = ((.5 * (error.detach() / amplitude).square() + amplitude.log()).mean()
                     - torch.logsumexp(log_weights.float() + log_density, dim=1).mean())

        labels = batch["spatial"]
        with torch.autocast(path.device.type, enabled=False):
            unnormalize = self.normalizer["action"].unnormalize
            predicted_tcp = tcp_mm(unnormalize(path.float()), self.flange_tip)
            target_tcp = tcp_mm(unnormalize(target.float()), self.flange_tip)
            raw_error = predicted_tcp - target_tcp
            tcp_error = F.smooth_l1_loss(raw_error / 10., torch.zeros_like(raw_error), reduction="none").mean(-1)
            tcp_loss = masked_mean(tcp_error, labels["future_valid"])
            # Put additional weight on the small moves that decide successful alignment and descent.
            axis_error = (raw_error[:, -1] * labels["critical_axis"]).sum(-1) / 10.
            critical_loss = masked_mean(F.smooth_l1_loss(axis_error, torch.zeros_like(axis_error), reduction="none"),
                                        labels["critical_valid"])

            uv = labels["overhead_uv"].flatten(0, 1)
            grid = features["grid"]
            dist = (grid[:, None] - uv[:, :, None]).square().sum(-1)
            heatmap = (-.5 * dist / 2.4**2).softmax(-1)
            point_error = -(heatmap * features["logits"].log_softmax(-1)).sum(-1)
            inside = ((uv >= grid[:, :1]) & (uv <= grid[:, -1:])).all(-1)
            vision_loss = masked_mean(point_error, labels["overhead_valid"].flatten(0, 1) & inside)
            wrist_valid = labels["wrist_valid"].flatten()
            gap_error = F.smooth_l1_loss(features["gap"], labels["wrist_gap"].flatten() / 30., reduction="none")
            height_loss = masked_mean(gap_error, wrist_valid)
            visible_error = F.binary_cross_entropy_with_logits(features["visible"], wrist_valid.float(), reduction="none")
            visible_loss = masked_mean(visible_error, labels["wrist_reviewed"].flatten())

        total = path_loss + diversity + 1.5 * tcp_loss + 1.5 * critical_loss + .25 * vision_loss + height_loss + .15 * visible_loss
        return dict(total=total, path=path_loss, diversity=diversity, tcp=tcp_loss, critical=critical_loss,
                    overhead=vision_loss, height=height_loss, visible=visible_loss)


def build_spatial_policy(stats, config):
    # Construct the identical initial ODE and backbone before attaching the new heads.
    # The subclass keeps the adapter's normalizer, integrator and command API.
    model = build_policy(stats, config)
    model.__class__ = SpatialB1
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1201)
        model.keypoints_fine = nn.Conv2d(64, 2, 1)
        model.keypoints_context = nn.Conv2d(128, 2, 1)
        model.wrist_geometry = nn.Sequential(nn.Linear(128 * 4 * 4, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2))
        model.geometry_condition = nn.Linear(config["history_steps"] * 6, config["cond_dim"], bias=False)
        nn.init.normal_(model.geometry_condition.weight, std=.04)
    axis = torch.arange(0, config["crop_size"], 4, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    model.register_buffer("keypoint_grid", torch.stack((x.flatten(), y.flatten()), -1)[None])
    model.register_buffer("flange_tip", torch.tensor(config["flange_tip_mm"], dtype=torch.float32))
    return model
