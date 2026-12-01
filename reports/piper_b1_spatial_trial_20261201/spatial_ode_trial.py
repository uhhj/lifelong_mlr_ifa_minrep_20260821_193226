"""Load the archived spatial ODE in the existing B1 console."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from b1_alignment_gate import OVERHEAD_TOLERANCE_MM, wrist_block
from b1_coupled_approach import plan
from b1_height_preview import HeightObserver
from b1_height_relative import features, vector
from catalog import WORK, digest
from ode_wrist_alignment import GroundedODE


def build_policy(stats, config):
    base = WORK / 'offline_diagnostics/b1_ode_lerobot_20261123/code'
    sys.path.insert(0, str(base))
    from spatial_policy import build_spatial_policy

    return build_spatial_policy(stats, config)


class SpatialTrial(GroundedODE):
    """Return the learned arm commands and keep the independent B1 grasp checks."""

    def __init__(self, profile):
        from runner import B1_COUPLED_CALIBRATION, WRIST_BUNDLE

        if digest(Path(__file__).with_name('spatial_policy.py')) != profile['alignment']['spatial_code_sha256']:
            raise ValueError('B1 空间 ODE 模型代码校验失败')
        calibration = Path(__file__).with_name('b1_coupled_calibration.json')
        if digest(calibration) != B1_COUPLED_CALIBRATION:
            raise ValueError('B1 收爪标定校验失败')
        self.calibration = json.loads(calibration.read_bytes())
        if self.calibration['profile_sha256'] != WRIST_BUNDLE:
            raise ValueError('B1 收爪标定版本不匹配')
        self.table_map = np.asarray(self.calibration['overhead_matrix'])
        self.calibration_profile = WRIST_BUNDLE
        self.observer = HeightObserver(self.calibration_profile)
        super().__init__(profile)
        self.capture_frame_encoder()
        self.workers = ThreadPoolExecutor(max_workers=2)
        self.near_view = False
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist_block(blank)
        self.prepare_wrist(blank)

    def close(self):
        self.workers.shutdown(wait=True)

    @torch.inference_mode()
    def capture_frame_encoder(self):
        self.frame_rgb = torch.zeros((2, 3, 128, 128), device='cuda')
        self.frame_q = torch.zeros((1, 7), device='cuda')
        self.frame_preprocess = []
        for name in ('overhead', 'wrist'):
            transform = self.model.obs_encoder.key_transform_map[name]
            crop, normalize = transform[1], transform[2]
            top = (128 - crop.crop_height) // 2
            left = (128 - crop.crop_width) // 2
            mean = torch.as_tensor(normalize.mean, device='cuda', dtype=torch.float32)[:, None, None]
            std = torch.as_tensor(normalize.std, device='cuda', dtype=torch.float32)[:, None, None]
            self.frame_preprocess.append((slice(top, top + crop.crop_height), slice(left, left + crop.crop_width), mean, std))
            if name == 'overhead':
                offset = torch.tensor([left, top], device='cuda', dtype=torch.float32)
                self.frame_grid = self.model.keypoint_grid + offset
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.frame_terms(self.frame_rgb, self.frame_q)
        torch.cuda.current_stream().wait_stream(stream)
        self.frame_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.frame_graph):
            self.frame_output = self.frame_terms(self.frame_rgb, self.frame_q)

    @torch.inference_mode()
    def encode_frame(self, pixels, q):
        """Cache the trained spatial encoder's per-frame terms before temporal fusion."""
        self.frame_rgb.copy_(torch.as_tensor(pixels, device='cuda').permute(0, 3, 1, 2))
        self.frame_rgb.div_(255.)
        self.frame_q.copy_(torch.as_tensor(q, dtype=torch.float32, device='cuda')[None])
        self.frame_graph.replay()
        return tuple(term.clone() for term in self.frame_output)

    def frame_terms(self, rgb, q):
        model = self.model
        state = model.normalizer['agent_pos'].normalize(q)
        pooled = []
        for i, name in enumerate(('overhead', 'wrist')):
            rows, cols, mean, std = self.frame_preprocess[i]
            image = (rgb[i:i+1, :, rows, cols] - mean) / std
            net = model.obs_encoder.key_model_map[name]
            fine = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(image)))))
            spatial = net.layer2(fine)
            late = net.layer4(net.layer3(spatial))
            pooled.append(net.fc(net.avgpool(late).flatten(1)))
            if i == 0:
                logits = model.keypoints_fine(fine).float() + F.interpolate(
                    model.keypoints_context(spatial).float(), size=fine.shape[-2:], mode='bilinear', align_corners=False)
                probability = logits.flatten(-2).softmax(-1)
                points = probability @ self.frame_grid
                confidence = probability.amax(-1)
            else:
                wrist = F.adaptive_avg_pool2d(spatial, (4, 4)).flatten(1)
                gap, visible = model.wrist_geometry(wrist).float().unbind(-1)
        relation = (points[:, 0] - points[:, 1]) / 16.
        support = visible.sigmoid()[:, None]
        geometry = torch.cat((relation, confidence, gap[:, None] * support, support), -1)
        common = torch.cat((*pooled, torch.zeros_like(state)), dim=1)
        return common, geometry, model._field_s(state)

    @torch.inference_mode()
    def base_forecast(self, anchor):
        pooled, geometry, feedback = zip(*self.features)
        condition = self.model.cond_net(torch.cat(pooled, dim=1))
        condition += self.model.geometry_condition(torch.cat(geometry, dim=1))
        self.condition.copy_(condition)
        self.field_state.copy_(feedback[-1])
        self.initial.copy_(self.action_scale.normalize(torch.as_tensor(anchor[None], device='cuda')))
        self.graph.replay()
        action = self.action_scale.unnormalize(self.output)[0].cpu().numpy()
        if action.shape != (8, 7) or not np.isfinite(action).all():
            raise ValueError('B1 空间 ODE 八步目标无效')
        return action

    def plan(self, anchor):
        self.base_plan = self.base_forecast(anchor)
        self.plan_mode = self.mode
        self.details = dict(applied=False, phase='spatial_ode')
        return self.base_plan

    def prepare_wrist(self, wrist):
        jobs = (self.workers.submit(self.observer.edge_data, wrist),
                self.workers.submit(self.observer.visible_face, wrist))
        return tuple(job.result() for job in jobs)

    def predict_recorded(self, pixels, query, stamp):
        if self.execution != int(query['execution']):
            self.observer = HeightObserver(self.calibration_profile)
            self.near_view = False
        jobs = None
        if self.near_view and query['gripper_phase'] == 'approach':
            wrist = np.ascontiguousarray(pixels[1, :, :, ::-1])
            jobs = (self.workers.submit(self.observer.edge_data, wrist),
                    self.workers.submit(self.observer.visible_face, wrist))
        action = super().predict_recorded(pixels, query, stamp)
        prepared = tuple(job.result() for job in jobs) if jobs is not None else None
        self.visual['aligned'] = False
        self.near_view = False
        uv = self.visual['block_uv']
        if uv is None or query['gripper_phase'] != 'approach':
            return action
        q = query['q']
        pose = self.aligner.flange(np.rad2deg(q[:6]))
        xyz = pose[:3, 3] + pose[:3, :3] @ self.aligner.par['tip']
        offset = np.r_[uv, 1.] @ self.table_map - xyz[:2]
        distance = float(np.linalg.norm(offset))
        if distance > OVERHEAD_TOLERANCE_MM:
            return action
        self.near_view = True
        if prepared is None:
            prepared = self.prepare_wrist(self.wrist)
        evidence = self.observer.update(stamp, self.wrist, q, pose, xyz.tolist(),
                                        dict(self.visual, distance_mm=distance), prepared, include_geometry=True)
        xy = None
        if evidence['wrist_ok'] and evidence['geometry']['pixels'] is not None:
            x, _ = features(evidence['geometry'], 'fused')
            xy = np.array([vector(fit, np.asarray(x)) for fit in self.calibration['xy_fits']])
        height = evidence['wrist_height_mm'] if evidence['height_source'] == 'settled_wrist' else evidence['relative_height_mm']
        gate = plan(wrist_xy=xy, overhead_near=evidence['overhead_ok'], height=height,
                    wrist_height=evidence['wrist_height_mm'], height_ready=evidence['height_source'] is not None)
        self.visual.update(aligned=gate.ready, spatial_grasp=dict(phase=gate.phase, relative_height_mm=height,
                           wrist_source=evidence['wrist_source'], wrist_evidence=evidence['wrist_evidence']))
        if self.trace['ready']:
            self.trace['alignment'].update(aligned=gate.ready, spatial_grasp=self.visual['spatial_grasp'])
        return action
