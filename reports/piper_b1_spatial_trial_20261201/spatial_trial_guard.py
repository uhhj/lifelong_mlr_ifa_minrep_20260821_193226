"""Check the spatial trial's bounded outgoing target against the demonstrated height range."""

import importlib.util
import math

from catalog import WORK, digest


GEOMETRY = 'offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py'


def read_flange(work, expected):
    path = work / GEOMETRY
    if digest(path) != expected:
        raise ValueError('B1 夹口运动学文件校验失败')
    spec = importlib.util.spec_from_file_location('b1_spatial_trial_fk', path)
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    return geometry.flange


class HeightLimit:
    def __init__(self, profile):
        cfg = profile['alignment']['spatial_envelope']
        self.floor = cfg['minimum_tcp_z_mm']
        self.tip = tuple(cfg['flange_tip_mm'])
        if len(self.tip) != 3 or not all(map(math.isfinite, (*self.tip, self.floor))):
            raise ValueError('B1 空间 ODE 高度检查配置无效')
        self.flange = read_flange(WORK, cfg['geometry_sha256'])

    def check(self, target):
        pose = self.flange([math.degrees(q) for q in target[:6]])
        height = float(pose[2, 3] + pose[2, :3] @ self.tip)
        if not math.isfinite(height) or height < self.floor:
            raise ValueError(f'B1 空间 ODE 下发前停止：夹口目标高度 {height:.2f} mm 低于示教下限 {self.floor:.2f} mm')
        return height
