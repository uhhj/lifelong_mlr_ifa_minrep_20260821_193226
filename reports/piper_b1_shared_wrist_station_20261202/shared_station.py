"""B1 shared tabletop localization and wrist bearing in the native eight-step predictor."""
import cv2
import numpy as np
import torch

from b1_alignment_gate import OVERHEAD_TOLERANCE_MM, wrist_block
from b1_height_preview import HeightObserver
from ode_live import B1Predictor, prepare_views
from relative_ode_trial import RelativeTrial, build_policy
from shared_approach import SharedLocator, XY_READY_MM, corrected_chunk, prepare_wrist_observation


class SharedTrial(RelativeTrial):
    def __init__(self, profile):
        super().__init__(profile)
        self.locator = SharedLocator(self.table_map, self.camera)
        self.route = None
        self.target = None

    def capture_relative(self):
        # These buffers belong to the parent CUDA graph and are refreshed on replay.
        def retain_features(module, arguments):
            self.shared_features = dict(arguments[0])
        handle = self.relative_head.register_forward_pre_hook(retain_features)
        try:
            super().capture_relative()
        finally:
            handle.remove()

    def route_for(self, target):
        if target.xy is None or (not target.full and abs(target.wrist_mm) <= XY_READY_MM):
            return ('hold',)
        if target.axis is not None and abs(target.wrist_mm) > XY_READY_MM:
            return ('wrist', int(np.sign(target.wrist_mm)), bool(target.edge_only))
        return ('shared_ode',)

    @torch.inference_mode()
    def plan(self, anchor):
        if self.closed:
            return super().plan(anchor)
        if self.route[0] in ('wrist','hold'):
            base = self.base_forecast(anchor)
            self.base_plan = base
            # These two branches use only the anchor, measured jaw and frozen ODE width.
            features = dict(anchor=torch.as_tensor(anchor[None]), origin=torch.as_tensor(self.xyz[None],dtype=torch.float32))
            action, mode = corrected_chunk(self.target,base,self.relative_head,features,self.history[-1][1],self.tip,self.dh)
            if not np.isfinite(action).all() or not np.array_equal(action[:,6],base[:,6]):
                raise ValueError('B1 腕部纠偏输出无效')
            self.details = dict(phase='shared_wrist_approach',arm_decision=mode)
            return action
        pixels = torch.as_tensor(np.stack([v for v, _ in self.history]), device='cuda')
        rgb = pixels.permute(1, 0, 4, 2, 3).contiguous().float().div_(255.)
        states = torch.as_tensor(np.stack([q for _, q in self.history]), device='cuda')[None]
        self.inputs['overhead'].copy_(rgb[0:1])
        self.inputs['wrist'].copy_(rgb[1:2])
        self.inputs['agent_pos'].copy_(states)
        self.relative_anchor.copy_(torch.as_tensor(anchor[None], device='cuda'))
        self.relative_graph.replay()
        base = self.relative_output[0][0].cpu().numpy()
        self.base_plan = base
        action, mode = corrected_chunk(self.target, base, self.relative_head, self.shared_features,
                                       self.history[-1][1], self.tip, self.dh)
        if action.shape != (8, 7) or not np.isfinite(action).all() or not np.array_equal(action[:, 6], base[:, 6]):
            raise ValueError('B1 共享定位八步预测无效')
        self.details = dict(phase='shared_wrist_approach', arm_decision=mode)
        return action

    @torch.inference_mode()
    def predict_recorded(self, pixels, query, stamp):
        if pixels.shape != (2, 480, 640, 3) or pixels.dtype != np.uint8:
            raise ValueError('B1 共享定位需要两路全分辨率 RGB')
        phase = query['gripper_phase']
        if phase not in ('approach', 'closing', 'carrying', 'released'):
            raise ValueError('B1 夹爪阶段无效')
        q = np.asarray(query['q'], dtype=np.float32)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('B1 反馈无效')
        if not self.history or stamp - self.last_stamp > 70_000_000:
            for buf in (self.raw, self.heat, self.history, self.features):
                buf.clear()
            self.chunk = self.route = None
        if self.execution != int(query['execution']):
            self.observer = HeightObserver(self.calibration_profile)
        self.closed = phase != 'approach'
        overhead = cv2.cvtColor(pixels[0],cv2.COLOR_RGB2BGR)
        wrist = cv2.cvtColor(pixels[1],cv2.COLOR_RGB2BGR)
        self.raw.append(overhead)
        if not self.closed:
            face_job = self.workers.submit(self.observer.visible_face, wrist)
            measurement_job = self.workers.submit(prepare_wrist_observation, wrist)
            stock = wrist_block(wrist)
        self.heat.append(self.heatmap(overhead))
        small = prepare_views((overhead, wrist))
        self.features.append(self.encode_frame(small, q))
        self.visual = dict(stamp=stamp, aligned=False, distance_mm=None, block_uv=None, wrist_box=None)
        if self.closed:
            next_route = ('after_close', phase)
            self.locator.reset()
        else:
            proposal = None
            if len(self.heat) == 8:
                logits = torch.stack(tuple(self.heat)).mean(0)
                proposal = self.aligner.det.positions(logits)[0].cpu().numpy()
            transform = self.aligner.flange(np.rad2deg(np.asarray(query['q'][:6], dtype=float)))
            xyz = transform[:3, 3] + transform[:3, :3] @ self.aligner.par['tip']
            self.xyz = xyz
            face = face_job.result()
            target = self.locator.observe(stamp, overhead, wrist, proposal, stock, face, transform[:3, :3], xyz, q[6],measurement_job.result())
            self.target = target
            distance = float(np.linalg.norm(target.xy-xyz[:2])) if target.full else None
            if distance is not None and distance <= OVERHEAD_TOLERANCE_MM and not target.edge_only:
                prepared = (self.observer.edge_data(wrist), face)
                self.visual['aligned'] = bool(self.locator.original_grasp(
                    target, self.observer, prepared, stamp, wrist, q, transform, xyz, stock, self.calibration))
            self.visual.update(distance_mm=distance, block_uv=proposal.tolist() if proposal is not None else None,
                wrist_box=stock, shared_xy_mm=target.xy.tolist() if target.xy is not None else None,
                full_xy=target.full, source=target.source, overhead_state=target.overhead_state,
                wrist_mm=target.wrist_mm, edge_only=bool(target.edge_only))
            next_route = self.route_for(target)
        if next_route != self.route:
            self.chunk = None
        self.route = next_route
        output = B1Predictor.predict_recorded(self, small, query, stamp)
        self.intent_widths = ()
        if self.trace['ready']:
            self.trace['alignment'] = dict(self.details, **self.visual)
            if not self.closed:
                anchor = query['previous_sent'] if query['execution'] else query['q']
                forecast = self.base_plan if self.trace['chunk_stamp'] == stamp else self.base_forecast(np.asarray(anchor, np.float32))
                self.intent_widths = forecast[:, 6]
        return output
