"""PiPER I1 joint-target ODE with independent continuous gripper slots."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


HISTORY = 8
HORIZON = 8
ARM_DIMS = 6
STATE_DIMS = 7
FEATURE_WIDTH = 128
CONDITION_WIDTH = 512
FIELD_WIDTH = 512
INTEGRATION_GAIN = 0.05


def group_norm(module):
    """Retain ImageNet affine weights while replacing batch running statistics."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            replacement = nn.GroupNorm(child.num_features // 16, child.num_features,
                                       eps=child.eps)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                replacement.bias.copy_(child.bias)
            setattr(module, name, replacement)
        else:
            group_norm(child)
    return module


def make_encoder(weights=None):
    resnet = resnet18(weights=None)
    if weights is not None:
        state = torch.load(Path(weights), map_location="cpu", weights_only=True)
        resnet.load_state_dict(state, strict=True)
    return group_norm(nn.Sequential(*list(resnet.children())[:-2]))


class SpatialEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.project = nn.Sequential(nn.Conv2d(512, 64, 1), nn.GroupNorm(4, 64), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
                                     nn.Linear(64 * 3 * 4, FEATURE_WIDTH), nn.LayerNorm(FEATURE_WIDTH))

    def forward(self, x):
        return self.project(self.backbone(x))


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(ARM_DIMS + STATE_DIMS, FIELD_WIDTH)
        self.context = nn.Linear(CONDITION_WIDTH, 4 * 2 * FIELD_WIDTH)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(FIELD_WIDTH, FIELD_WIDTH),
                                                   nn.LayerNorm(FIELD_WIDTH)) for _ in range(4))
        self.output = nn.Linear(FIELD_WIDTH, ARM_DIMS)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)

    def condition(self, z):
        return self.context(z).reshape(-1, 4, 2, FIELD_WIDTH)

    def forward(self, action, obs, conditioning):
        x = F.silu(self.input(torch.cat((action, obs), dim=-1)))
        for index, layer in enumerate(self.blocks):
            gain, bias = conditioning[:, index].unbind(dim=1)
            x = x + 0.5 * F.silu(layer(x) * (1 + gain) + bias)
        return self.output(x).float() * INTEGRATION_GAIN


class I1Policy(nn.Module):
    def __init__(self, metadata, weights=None):
        super().__init__()
        for name in ("state_center", "state_scale", "command_center", "command_scale"):
            value = torch.as_tensor(metadata[name], dtype=torch.float32)
            if value.shape != (STATE_DIMS,) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid normalizer {name}")
            if name.endswith("_scale") and not (value > 0).all():
                raise ValueError(f"Non-positive normalizer {name}")
            self.register_buffer(name, value)
        self.register_buffer("rgb_center", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("rgb_scale", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        encoder = make_encoder(weights)
        self.encoders = nn.ModuleList((SpatialEncoder(encoder), SpatialEncoder(deepcopy(encoder))))
        self.condition = nn.Sequential(nn.Linear(HISTORY * 2 * FEATURE_WIDTH, CONDITION_WIDTH),
                                       nn.LayerNorm(CONDITION_WIDTH), nn.SiLU(),
                                       nn.Linear(CONDITION_WIDTH, CONDITION_WIDTH))
        self.field = Field()
        self.gripper = nn.Sequential(nn.Linear(CONDITION_WIDTH + STATE_DIMS, 256), nn.LayerNorm(256),
                                     nn.SiLU(), nn.Linear(256, HORIZON))

    def state_normalized(self, state):
        return (state - self.state_center) / self.state_scale

    def command_normalized(self, command):
        return (command - self.command_center) / self.command_scale

    def denormalize(self, command):
        return command * self.command_scale + self.command_center

    def encode(self, images, history, jitter=None):
        """Encode distinct frames once and restore eight ordered frames per window."""
        streams = []
        for view, encoder in enumerate(self.encoders):
            x = images[:, view].to(dtype=torch.float32, memory_format=torch.channels_last) / 255.0
            if jitter is not None:
                y, x_offset, gain, brightness = jitter[view]
                if y or x_offset:
                    h, w = x.shape[-2:]
                    x = F.pad(x, (4, 4, 4, 4), mode="replicate")[:, :, 4+y:4+y+h, 4+x_offset:4+x_offset+w]
                x = (x * gain + brightness).clamp_(0, 1)
            x = ((x - self.rgb_center) / self.rgb_scale).contiguous(memory_format=torch.channels_last)
            features = encoder(x)
            streams.append(features[history].flatten(1))
        return self.condition(torch.cat(streams, dim=-1))

    def integrate(self, start, obs, condition):
        gains = self.field.condition(condition)
        points = []
        current = start.float()
        for _ in range(HORIZON):
            k1 = self.field(current, obs, gains)
            k2 = self.field(current + 0.5 * k1, obs, gains)
            k3 = self.field(current + 0.5 * k2, obs, gains)
            k4 = self.field(current + k3, obs, gains)
            current = current + (k1 + 2 * k2 + 2 * k3 + k4) / 6
            points.append(current)
        return torch.stack(points, dim=1)

    def forward(self, images, history, obs, arm_start, jitter=None):
        condition = self.encode(images, history, jitter)
        arm = self.integrate(arm_start, obs, condition)
        jaw = self.gripper(torch.cat((condition, obs), dim=-1)).float()
        return torch.cat((arm, jaw.unsqueeze(-1)), dim=-1)


@torch.inference_mode()
def predict_raw(model, history_images, state, previous_cmd):
    """Use clean feedback and the prior applied command to return [B,8,7] rad+mm."""
    device = model.state_center.device
    images = torch.as_tensor(np.asarray(history_images), device=device)
    state = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=device)
    previous_cmd = torch.as_tensor(np.asarray(previous_cmd), dtype=torch.float32, device=device)
    b = images.shape[0]
    if images.ndim != 6 or images.shape[1:4] != (HISTORY, 2, 3) or images.dtype != torch.uint8:
        raise ValueError("Expected RGB uint8 histories [B,8,2,3,H,W]")
    if state.shape != (b, STATE_DIMS) or previous_cmd.shape != state.shape:
        raise ValueError("Expected feedback and previous commands [B,7]")
    history = torch.arange(b * HISTORY, device=device).reshape(b, HISTORY)
    obs = model.state_normalized(state)
    anchor = model.command_normalized(previous_cmd)[:, :ARM_DIMS]
    precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.autocast(device_type=device.type, enabled=False)
    with precision:
        raw = model.denormalize(model(images.flatten(0, 1), history, obs, anchor))
    return raw.cpu().numpy()
