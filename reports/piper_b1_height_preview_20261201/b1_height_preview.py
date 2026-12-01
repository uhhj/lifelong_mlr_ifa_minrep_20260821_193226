"""Observe relative grasp height and emit virtual close events for the B1 preview."""

import json
import math
from pathlib import Path

from b1_placement import B1Placement, CLOSE_MM


class PreviewGate:
    def __init__(self, log, fresh_ns):
        self.log = log
        self.fresh_ns = fresh_ns
        self.gate = B1Placement()
        self.first_close_ns = None

    def observe(self, msg, now, requested, last_sample):
        stamp = msg["stamp"]
        evidence = msg.get("height_observation") or {}
        fresh = (stamp == requested and stamp > last_sample and 0 <= now - stamp <= self.fresh_ns)
        geometry = (evidence.get("stamp") == stamp and evidence.get("aligned") is True
                    and evidence.get("height_source") in ("primary", "settled_wrist"))
        xyz = msg.get("tip_xyz_mm")
        q = msg.get("q")
        p = msg.get("p")
        valid = (fresh and msg.get("full") is True and xyz is not None and len(xyz) == 3
                 and q is not None and len(q) == 7 and p is not None and len(p) == 7
                 and all(map(math.isfinite, (*xyz, *q, *p))))
        goal = None
        if self.first_close_ns is None and valid:
            goal = self.gate.next_goal(stamp, bool(msg.get("close_intent")), xyz, q[6],
                                       vision=dict(stamp=stamp, aligned=geometry))
        elif self.first_close_ns is None:
            self.gate = B1Placement()
        if goal == CLOSE_MM:
            self.first_close_ns = stamp
        row = dict(event="b1_height_preview", clock="CLOCK_MONOTONIC", stamp=stamp, mono_ns=now,
                   sample_age_ms=(now - stamp) / 1e6, fresh=fresh, valid_prediction=valid,
                   close_intent=bool(msg.get("close_intent")), aligned_ticks=self.gate.aligned_ticks,
                   sample_eligible=bool(valid and geometry), first_virtual_close_ns=self.first_close_ns,
                   virtual_close_mm=CLOSE_MM if goal == CLOSE_MM else None,
                   observations=evidence, images=msg.get("images"), feedback_ns=msg.get("feedback_ns"))
        self.log(row)
        return row

    @staticmethod
    def display(row):
        evidence = row["observations"]
        source = {"direct": "腕部直接", "supplement": "当前边缘补偿"}.get(evidence.get("wrist_source"), "腕部未确认")
        height = evidence.get("relative_height_mm")
        if row["first_virtual_close_ns"] is not None:
            status = "已记录虚拟收爪"
        elif not row["valid_prediction"]:
            status = "等待新鲜完整的预测"
        elif not row["sample_eligible"]:
            status = {"height": "高度拦截", "overhead": "等待俯视对准",
                      "wrist": "等待腕部证据"}.get(evidence.get("reason"), "等待抓取条件")
        else:
            status = f"连续 {min(row['aligned_ticks'], 3)}/3 帧"
        return f"相对高度 {height:+.1f} mm · {source} · {status}" if height is not None else f"相对高度 — · {source} · {status}"


class HeightObserver:
    def __init__(self, profile_sha256):
        # The existing guard process uses its own SDK interpreter. Only the inference
        # process needs the vision stack.
        from b1_height_vision import edge_data, supported_box, visible_face
        from b1_height_memory import WristMemory
        from b1_alignment_gate import wrist_centered
        from b1_height_relative import RelativeHeight
        from b1_height_descent import DescentAfterPause

        cfg = json.loads(Path(__file__).with_name("b1_height_calibration.json").read_bytes())
        if cfg["profile_sha256"] != profile_sha256:
            raise ValueError("B1 相对高度校准与当前权重不匹配")
        self.calibration_id = cfg["calibration_id"]
        self.edge_data = edge_data
        self.visible_face = visible_face
        self.current_edges = self.current_face = None
        self.memory = WristMemory(lambda image: self.current_edges, supported_box,
                                  lambda image: self.current_face, wrist_centered)
        self.relative = RelativeHeight(cfg["moving"], cfg["wrist"])
        self.tracker = DescentAfterPause(cfg["post_pause_settings"])
        self.pause_band = cfg["post_pause_height_band_mm"]
        self.maximum_edge = cfg["supplement_edge_max"]
        self.frame = 0

    def update(self, stamp, image, q, transform, xyz, visual, prepared):
        from b1_alignment_gate import OVERHEAD_TOLERANCE_MM, wrist_centered
        from b1_height_memory import compatible
        from b1_height_vision import fingertip, measurements, supported_box

        self.frame += 1
        self.current_edges, self.current_face = prepared
        distance = visual.get("distance_mm") if visual.get("stamp") == stamp else None
        stock = visual.get("wrist_box") if distance is not None else None
        overhead = distance is not None and distance <= OVERHEAD_TOLERANCE_MM
        direct = bool(overhead and wrist_centered(stock, q[6]))
        support, support_reason, face, box = self.memory.update(stamp, image, q[6], stock, overhead)
        source = "direct" if direct else "supplement" if support else None
        if direct:
            box = supported_box(self.current_edges, stock)
            if box is None:
                box = face if face is not None and compatible(face, stock) else stock
        pixels = measurements(image, box, fingertip) if source else None
        row = dict(xyz=xyz, up=transform[2, :3].tolist(), source=source, pixels=pixels)
        optical = None
        if pixels is not None:
            x, y, width, _, left, right = pixels
            if left is not None and right is not None:
                optical = dict(normalized_offset=(y - (left[1] + right[1]) / 2) / width,
                               wood_width_px=width, wood_center_x_px=x + width / 2)
        pause = self.tracker.step(dict(stamp=stamp, frame=self.frame, z_mm=xyz[2], optical=optical,
                                       new_over=overhead, wrist=direct, supplement=bool(support)),
                                  self.pause_band[0] <= xyz[2] <= self.pause_band[1])
        after_pause = bool(support and pause and pause["allow"])
        edge_ok = optical is not None and optical["normalized_offset"] <= self.maximum_edge
        wrist_ok = direct or bool(support and (edge_ok or after_pause))
        height, wrist_height, settled, method = self.relative.update(stamp, row)
        reason = "overhead" if not overhead else "wrist" if not wrist_ok else "height" if method is None else "eligible"
        return dict(stamp=stamp, relative_height_mm=height, wrist_height_mm=wrist_height, height_source=method,
                    wrist_source=source, wrist_evidence=support_reason, wrist_ok=wrist_ok, optical=optical,
                    after_pause=after_pause, settled=settled, distance_mm=distance, overhead_ok=bool(overhead),
                    reason=reason, aligned=reason == "eligible", calibration_id=self.calibration_id)
