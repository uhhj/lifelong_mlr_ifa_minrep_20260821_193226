"""Frozen relative-position policy with the installed B1 STOP and grasp route."""
import numpy as np
import torch

from catalog import WORK,digest
from spatial_ode_trial import SpatialTrial,build_policy
from relative_policy import RelativeApproach
from relative_station_ik import solve,pose


class RelativeTrial(SpatialTrial):
    def __init__(self,profile):
        cfg=profile['alignment']['relative']
        path=WORK/cfg['checkpoint']
        if digest(path)!=cfg['sha256']:
            raise ValueError('B1 相对位置纠偏头摘要不匹配')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if (saved['parent_sha256'],saved['manifest_sha256'],saved['epoch'])!=(
                profile['alignment']['base_sha256'],profile['manifest'],50):
            raise ValueError('B1 相对位置纠偏头与基础权重不配套')
        self.relative_head=RelativeApproach().cuda().eval()
        self.relative_head.load_state_dict(saved['state'],strict=True)
        self.far_axis=-np.asarray(cfg['axes_base_xy'][1],dtype=float)
        super().__init__(profile)
        from spatial_policy import DH
        self.dh=DH
        self.tip=self.model.flange_tip.cpu().numpy().astype(float)
        self.capture_relative()

    @torch.inference_mode()
    def capture_relative(self):
        self.inputs={k:torch.zeros((1,8,3,128,128),device='cuda') for k in ('overhead','wrist')}
        self.inputs['agent_pos']=torch.zeros((1,8,7),device='cuda')
        self.relative_anchor=torch.zeros((1,7),device='cuda')
        def evaluate():
            from spatial_policy import tcp_mm
            cond,feedback,vision=self.model.encode_spatial(self.inputs)
            norm=self.model.normalizer['action']
            plan=norm.unnormalize(self.model.integrate(norm.normalize(self.relative_anchor),feedback,cond,8))
            state=self.inputs['agent_pos']
            tcp=tcp_mm(state,self.model.flange_tip)
            origin=tcp[:,-1];baseline=tcp_mm(plan,self.model.flange_tip)-origin[:,None]
            wood=vision['points'].reshape(1,8,2,2)[:,-4:,0].mean(1)
            uv=(wood+.5)*5.-.5-self.pad_offset
            feat=dict(origin=origin,baseline=baseline,uv=uv,velocity=(origin-tcp[:,-4])/3.,
                state=state[:,-1],anchor=self.relative_anchor,gap=vision['gap'].reshape(1,8)[:,-1],
                visible=vision['visible'].reshape(1,8)[:,-1].sigmoid())
            wanted,_,_=self.relative_head(feat)
            table=self.relative_head.table
            off=uv@table[:2]+table[2]-origin[:,:2]
            return plan,wanted-baseline[:,:,:2],off,origin
        self.pad_offset=self.relative_anchor.new_tensor([0.,80.])
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):evaluate()
        torch.cuda.current_stream().wait_stream(stream)
        self.relative_graph=torch.cuda.CUDAGraph()
        # torchvision.Normalize checks std with a host sync, which CUDA capture
        # forbids. Check its fixed values once and capture the same arithmetic.
        def crop(image,name):
            index=('overhead','wrist').index(name)
            rows,cols,mean,std=self.frame_preprocess[index]
            offset=image.new_full((len(image),2),cols.start)
            assert rows.start==cols.start
            return image[:,:,rows,cols].clone().sub_(mean).div_(std),offset
        assert all(torch.all(std>0) for _,_,_,std in self.frame_preprocess)
        self.model._crop=crop
        try:
            with torch.cuda.graph(self.relative_graph):
                self.relative_output=evaluate()
        finally:
            del self.model._crop

    @torch.inference_mode()
    def plan(self,anchor):
        if len(self.history)!=8:raise ValueError('B1 相对位置历史不足八帧')
        pixels=torch.as_tensor(np.stack([v for v,_ in self.history]),device='cuda')
        rgb=pixels.permute(1,0,4,2,3).contiguous().float().div_(255.)
        states=torch.as_tensor(np.stack([q for _,q in self.history]),device='cuda')[None]
        self.inputs['overhead'].copy_(rgb[0:1]);self.inputs['wrist'].copy_(rgb[1:2])
        self.inputs['agent_pos'].copy_(states)
        self.relative_anchor.copy_(torch.as_tensor(anchor[None],device='cuda'))
        self.relative_graph.replay()
        base,offset,off,origin=(x[0].cpu().numpy() for x in self.relative_output)
        self.base_plan=base
        action,fraction=solve(base,offset,self.tip,self.dh)
        if not np.isfinite(action).all() or not np.array_equal(action[:,6],self.base_plan[:,6]):
            raise ValueError('B1 相对位置策略产生无效关节或开度目标')
        tcp,_=pose(action[-1:,:6].astype(float),self.tip,self.dh)
        delta=(tcp[0]-origin)[:2]
        self.plan_mode=self.mode
        self.details=dict(applied=bool(np.any(action[:,:6]!=self.base_plan[:,:6])),phase='relative_position_ode',
              relative_position=dict(block_minus_jaw_xy_mm=off.tolist(),far_offset_mm=float(off@self.far_axis),
              eighth_step_xy_mm=delta.tolist(),eighth_step_far_mm=float(delta@self.far_axis),
              eighth_step_distance_reduction_mm=float(np.linalg.norm(off)-np.linalg.norm(off-delta)),
              solved_fraction=fraction.tolist()))
        return action
