"""One frozen replay after training; score joint outputs via the archived station FK."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from relative_policy import RelativeApproach,predict,tcp_pose
from train_relative import load_parent,read,write,sha,PARENT_SHA,ROOT
from score import summarize


def evaluate(work):
    parent=work/'offline_diagnostics/b1_spatial74_20261202'
    sys.path.insert(0,str(parent))
    from replay_after_training import replay_args
    args=replay_args(work)
    sys.argv=['evaluate.py',*map(str,args)]
    sys.path.insert(0,str(args[6]))
    import inputs as archive
    from spatial_policy import tcp_mm
    old_station,station,_=archive.init()
    del old_station
    base=load_parent(parent)
    fit=read(ROOT/'fit.json')
    ck=ROOT/'relative.pt'
    assert fit['parent_sha256']==PARENT_SHA and sha(ck)==fit['head_sha256']
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    assert saved['parent_sha256']==PARENT_SHA and saved['epoch']==50
    head=RelativeApproach().cuda().eval();head.load_state_dict(saved['state'])
    ref=read(parent/'episode_outcomes.json')
    windows=defaultdict(list)
    for row in ref['windows']:windows[row['episode']].append(row)
    checked=set()
    numeric=defaultdict(list)
    def fk(q):
        return archive.xyz(station,q[0,-1].cpu().numpy())
    solver_counts=defaultdict(lambda:defaultdict(int))
    def plans(obs,anchor,category):
        new,f,wanted=predict(base,head,obs,anchor)
        old=f['plan']
        p,r=tcp_pose(new[...,:6].double(),base.flange_tip)
        xy_error=(p[:,:2]-(wanted+f['origin'][:,None,:2]).reshape(-1,2)).norm(dim=1)
        p0,r0=tcp_pose(old[...,:6].double(),base.flange_tip)
        scale=f['ik_fraction'].reshape(-1)
        target=p0[:,:2]+((wanted-f['baseline'][:,:,:2]).reshape(-1,2)*scale[:,None])
        requested_error=(p[:,:2]-target).norm(dim=1)
        assert float(requested_error.max())<.101 and float((p[:,2]-p0[:,2]).abs().max())<.101
        assert (xy_error<=(wanted-f['baseline'][:,:,:2]).reshape(-1,2).norm(dim=1)+.101).all()
        for name,mask in [('full',scale==1),('reduced',(scale>0)&(scale<1)),('original',scale==0)]:
            solver_counts[category][name]+=int(mask.sum())
        z=(p[:,2]-p0[:,2]).abs()
        q=(old-new).abs()
        assert torch.equal(new[...,6],old[...,6]) and torch.isfinite(new).all()
        assert (p-tcp_mm(new,base.flange_tip).reshape(-1,3)).abs().max()<.001
        numeric['max_eight_step_xy_error_mm'].append(float(xy_error.max()))
        numeric['max_eight_step_z_drift_mm'].append(float(z.max()))
        numeric['max_joint_change_deg'].append(float(torch.rad2deg(q[...,:6].max())))
        cos=((r.transpose(1,2)@r0).diagonal(dim1=1,dim2=2).sum(1)-1)/2
        assert float(torch.rad2deg(cos.clamp(-1,1).acos()).max())<.101
        numeric['max_eight_step_orientation_drift_deg'].append(float(torch.rad2deg(cos.clamp(-1,1).acos()).max()))
        return fk(old),fk(new)
    def metric(start,goal,delta,expert):
        planar=delta[:2]
        return [float(planar@expert[:2]/max(np.linalg.norm(expert[:2]),1e-12)),
                float(np.linalg.norm(start[:2]-goal)-np.linalg.norm(start[:2]+planar-goal)),float(delta[2])]
    outcomes=[];history={};baselines=[]
    for group in ('regression','archive'):
        for ep,rec in archive.subjects(group):
            assert ep not in fit['train_ids'] and ep not in checked
            checked.add(ep)
            pick=windows[ep];c=rec['close']
            upto=max([c-18,*[r['frame'] for r in pick]])+9
            frames,*_=archive.episode_arrays(rec,upto)
            _,_,_,_,tip,_,_,goal=archive.recorded(rec,station)
            for r in pick:
                t=r['frame']; s=frames.batch(torch.tensor([t],device='cuda'))
                old,new=plans(s['obs'],s['action'][:,7],'natural')
                expert=tip[t+8]-tip[t]
                assert np.max(abs(np.asarray(metric(tip[t],goal,expert,expert))-r['expert']))<.001
                a=metric(tip[t],goal,old-tip[t],expert);b=metric(tip[t],goal,new-tip[t],expert)
                baselines.append(max(abs(np.array(a)-r['spatial'])))
                outcomes.append(dict(episode=ep,frame=t,group=group,phase=r['phase'],direction=r['direction'],
                                     expert=r['expert'],current=a,relative=b))
            if group=='regression':
                s=frames.batch(torch.tensor([c-18],device='cuda'))
                history[ep]=(s['obs'],s['action'][:,7],rec['visual_goal'])
            del frames
        print(group,'complete',len(checked),flush=True)
    swaps=[]
    for r in ref['swaps']:
        ep,donor,view=r['recipient'],r['donor'],r['view']
        source,anchor,goal=history[ep];other,_,away=history[donor]
        unit=(away-goal)/np.linalg.norm(away-goal)
        aa,bb=plans(source,anchor,'swap_reference')
        obs=dict(source,overhead=other['overhead'])
        if view=='both':obs['wrist']=other['wrist']
        a,b=plans(obs,anchor,'swap_input')
        v1=float((a-aa)[:2]@unit);v2=float((b-bb)[:2]@unit)
        baselines.append(abs(v1-r['spatial']))
        swaps.append(dict(pair=r['pair'],recipient=ep,donor=donor,view=view,direction=r['direction'],
                          current=v1,relative=v2))
    assert max(baselines)<.02 and len(checked)==52
    result=dict(identity=dict(parent_sha256=PARENT_SHA,head_sha256=sha(ck)),replay_ids=sorted(checked),
                original_max_abs_replay_error_mm=max(baselines),windows=outcomes,swaps=swaps,solver_counts=solver_counts,
                solver={k:dict(median=float(np.median(v)),p95=float(np.percentile(v,95)),max=max(v)) for k,v in numeric.items()})
    write(ROOT/'outcomes.json',result);write(ROOT/'scores.json',summarize(result))
    print('FINAL',len(outcomes),len(swaps),'parity',max(baselines),flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        evaluate(Path(sys.argv[1]))
