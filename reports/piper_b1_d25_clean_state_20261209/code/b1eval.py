"""Select a Train50 B1 D EMA on validation, then score held-out B1 demonstrations."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path

import cv2
import numpy as np
import torch


GROUPS = ('多摆位', '纠偏', '密集摆位')
SLOTS = 8
RULE = ['approach_mm', 'endpoint_mm', 'rotation_deg', 'epoch']


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_once(path, record):
    data = (json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False) + '\n').encode('utf8')
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Previous evaluation differs at {path.name}')
        return
    temp = path.with_suffix('.partial')
    temp.write_bytes(data)
    temp.replace(path)


def med(xs):
    return round(float(np.median(xs)), 6) if len(xs) else None


def spans(flag, gap, n):
    ids = np.flatnonzero(flag)
    if not len(ids):
        return []
    connected = (np.diff(ids) == 1) & ~gap[ids[:-1]]
    return [(int(run[0]), int(run[-1])+1) for run in np.split(ids, np.flatnonzero(~connected)+1) if len(run) >= n]


def events(width, valid, gap, n):
    closed = spans(valid & (width < 50), gap, n)
    opened = spans(valid & (width >= 50), gap, n)
    c = closed[0][0] if closed else None
    o = next((a for a, _ in opened if c is not None and a >= c+n), None)
    return dict(close=c, release=o)


def timing(jaw, ref_width, valid, gap, stamps, n):
    # Keep the reference event visible even when the model did not cover it.
    prediction_valid = valid & np.isfinite(jaw)
    reference = events(ref_width, valid, gap, n)
    predicted = events(jaw, prediction_valid, gap, n)
    report = {'phases': {}, 'early_carry_open': None}
    for phase in ('close', 'release'):
        a = reference[phase]
        b = predicted[phase]
        row = dict(expert_row=a, predicted_row=b)
        if a is None:
            row['status'] = 'no_expert_event'
        elif not prediction_valid[a:a+n].all():
            row['status'] = 'reference_not_covered'
        elif b is None:
            row['status'] = 'no_predicted_event'
        else:
            row.update(status='timed', offset_frames=b-a,
                       offset_ms=round((int(stamps[b])-int(stamps[a]))/1e6, 4),
                       abs_within_eight=abs(b-a)<=8)
        report['phases'][phase] = row
    if None not in reference.values() and predicted['close'] is not None:
        start = max(reference['close'], predicted['close'])+n
        stop = reference['release']
        sl = slice(start, stop)
        if start<stop and spans(prediction_valid[sl], gap[sl], n):
            report['early_carry_open'] = bool(spans(prediction_valid[sl] & (jaw[sl]>=50) & (ref_width[sl]<50), gap[sl], n))
    return report


class Cache:
    def __init__(self, path):
        self.path = path
        self.meta = read(path/'metadata.json')
        self.startup = read(path/'startup.json')
        for name in ('images','state','command','prefix','stamps_ns','gap_after','gripper_valid'):
            setattr(self, name, np.load(path/(name+'.npy'), mmap_mode='r', allow_pickle=False))

    def episodes(self, split):
        ids = np.load(self.path/(split+'.npy'), allow_pickle=False)
        assert len(np.unique(ids)) == len(ids)
        out = []
        for j, (ep, st) in enumerate(zip(self.meta['episodes'], self.startup)):
            if ep['split'] != split:
                continue
            lo, hi = ep['start'], ep['stop']
            ordinary = np.sort(ids[(ids>=lo) & (ids<hi)]).astype(int)
            assert len(ordinary)==ep['windows'] and np.all(ordinary>=lo+7) and np.all(ordinary+7<hi)
            assert not self.gap_after[ordinary[:,None]+np.arange(-7,7)].any()
            eligible = st['status']=='eligible'
            bases = np.r_[lo,ordinary] if eligible else ordinary
            assert np.all(np.diff(bases)>0)
            if eligible:
                assert not self.gap_after[lo:lo+7].any()
            out.append(dict(ep=ep, j=j, bases=bases))
        assert len(out)==8 and sum(len(x['bases'])-(self.startup[x['j']]['status']=='eligible') for x in out)==len(ids)
        return out

    def history(self, e, i):
        lo=e['ep']['start']
        if i==lo:
            assert self.startup[e['j']]['status']=='eligible'
            return np.concatenate([self.prefix[e['j']],self.images[lo:lo+1]])
        assert i>=lo+7
        return self.images[i-7:i+1]


def timing_summary(rows, n):
    outcomes=[r['timing'][str(n)] for r in rows]
    out={}
    for phase in ('close','release'):
        v=[x['phases'][phase] for x in outcomes]
        timed=[x for x in v if x['status']=='timed']
        out[phase]=dict(episodes=len(v), expert=sum(x['expert_row'] is not None for x in v),
                        scored=sum(x['status'] in ('timed','no_predicted_event') for x in v),
                        statuses=dict(Counter(x['status'] for x in v)),
                        hit_within8=sum(x['abs_within_eight'] for x in timed),
                        median_signed_ms=med([x['offset_ms'] for x in timed]),
                        median_abs_ms=med([abs(x['offset_ms']) for x in timed]))
    out['early_carry_open']=sum(x['early_carry_open'] is True for x in outcomes)
    out['carry_scored']=sum(x['early_carry_open'] is not None for x in outcomes)
    return out


def aggregate(rows):
    out=dict(episodes=len(rows), approach_episodes=sum(x['approach_mm'] is not None for x in rows))
    for k in ('approach_mm','endpoint_mm','rotation_deg'):
        out[k]=med([x[k] for x in rows if x[k] is not None])
    for k in ('windows','approach_windows','timing_covered','frames'):
        out[k]=sum(r[k] for r in rows)
    out['timing3']=timing_summary(rows,3)
    out['timing1']=timing_summary(rows,1)
    return out


def wrist_offset(chw):
    """At 192x144 locate one compact wood face and two separate dark inner finger edges."""
    rgb=np.ascontiguousarray(chw.transpose(1,2,0))
    selected=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(7,36,42),(32,244,235))
    selected[:44]=0
    selected[:,:20]=0
    selected[:,172:]=0
    _,_,stats,centers=cv2.connectedComponentsWithStats(selected)
    options=[]
    for (x,y,w,h,a),(cx,cy) in zip(stats[1:],centers[1:]):
        if 20<=w<=50 and 20<=h<=50 and a>=500 and a>=.48*w*h and x>20 and y>44 and x+w<172 and y+h<144:
            options.append(cx)
    if len(options)!=1:
        return None
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edges=[]
    for line in (113,115,117):
        l=np.flatnonzero(gray[line,:100]<38)
        r=np.flatnonzero(gray[line,110:]<38)
        if len(l) and len(r):
            distance=110+r[0]-l[-1]
            if 38<=distance<=110:
                edges.append((110+r[0]+l[-1])/2)
    if len(edges)<2 or np.ptp(edges)>6:
        return None
    return float(options[0]-np.median(edges))


def directional(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),toward_gt1=int((a>1).sum()),away_gt1=int((a<-1).sum()),
                within_1=int((abs(a)<=1).sum()),signed_median_mm=med(a))


def vectors(c,e,indices):
    h=np.stack([c.history(e,i) for i in indices])
    q=np.array(c.state[indices])
    prev=np.stack([c.state[i] if i==e['ep']['start'] else c.command[i-1] for i in indices])
    return h,q,prev


@torch.inference_mode()
def evaluate_episode(c,e,predict,geom,camera,wrist_left,detailed):
    ep=e['ep']
    lo,hi=ep['start'],ep['stop']
    cut=slice(lo,hi)
    q=c.state[cut]; a=c.command[cut]
    valid=c.gripper_valid[cut].astype(bool);gap=c.gap_after[cut].astype(bool)
    stamp=c.stamps_ns[cut]
    close=events(a[:,6],valid,gap,3)['close']
    # Match I1 selection fallback if the expert has no clean closure.
    stop=int(close) if close is not None else 39
    bases=e['bases']; local=bases-lo
    ref,rr=geom.fk(a[local+7,:6].astype(float))
    jaw=np.full(hi-lo,np.nan)
    xyz=[];rot=[]
    next_allowed=lo
    for k in range(0,len(bases),16):
        ix=bases[k:k+16]
        paths,rotation,width=predict(*vectors(c,e,ix))
        xyz.append(np.array(paths[:,-1]));rot.append(np.array(rotation[:,-1]))
        for i,w in zip(ix,width):
            if i>=next_allowed:
                jaw[i-lo:i-lo+8]=w
                next_allowed=i+8
    xyz=np.concatenate(xyz);rot=np.concatenate(rot)
    err=np.linalg.norm(xyz-ref,axis=1)
    angle=geom.rotation_deg(rot,rr)
    assert np.isfinite(err).all() and np.isfinite(angle).all()
    approach=local+7<=stop
    timing_info={str(n):timing(jaw,a[:,6],valid,gap,stamp,n) for n in (1,3)}
    result=dict(episode=ep['episode_id'],group=ep['group'],reverse_rank=ep['reverse_rank'],
                windows=len(bases),approach_windows=int(approach.sum()),frames=hi-lo,
                fallback_40=close is None,approach_mm=round(float(err[approach].mean()),6) if approach.any() else None,
                endpoint_mm=round(float(err.mean()),6),rotation_deg=round(float(angle.mean()),6),
                timing_covered=int(np.isfinite(jaw).sum()),timing=timing_info)
    if detailed and close is not None:
        # Establish actual correction against each recorded successful closure.
        # In a contiguous segment track the largest past increase in horizontal
        # distance to that closure. Retain recovery windows moving back towards it.
        current=geom.fk(q[:,:6].astype(float))[0]
        final=geom.fk(a[close,:6].astype(float))[0]
        d=np.linalg.norm(current[:,:2]-final[:2],axis=1)
        rise=np.zeros(len(d));low=d[0]
        for i in range(1,len(d)):
            if gap[i-1]:
                low=d[i]
            else:
                low=min(low,d[i])
                rise[i]=max(rise[i-1],d[i]-low)
        projected=[];improved=[];expert_mm=[]
        wrist_projected=[];wrist_expert=[]
        for j,i in enumerate(local):
            if i+7>close or d[i]<5:
                continue
            residual=(final[:2]-current[i,:2])/d[i]
            expert=(ref[j,:2]-current[i,:2])
            model=(xyz[j,:2]-current[i,:2])
            if rise[i]>=5 and d[i]-d[i+7]>=2 and float(expert@residual)>1:
                projected.append(float(model@residual));expert_mm.append(float(expert@residual))
                improved.append(float(d[i]-np.linalg.norm(final[:2]-xyz[j,:2])))
            dx=wrist_offset(c.images[i+lo,1])
            if dx is None or abs(dx)<5 or q[i,6]<60:
                continue
            axis=wrist_left(q[i,:6].astype(float),camera)
            score=-np.sign(dx)
            correct=(expert@axis)*score
            if correct>1:
                wrist_projected.append(float((model@axis)*score));wrist_expert.append(float(correct))
        result['recovery']=dict(**directional(projected),samples_signed_mm=projected,
                                endpoint_closer=sum(v>0 for v in improved),median_improvement_mm=med(improved),
                                median_expert_projection_mm=med(expert_mm))
        result['visible_direction']=dict(**directional(wrist_projected),samples_signed_mm=wrist_projected,
            median_expert_projection_mm=med(wrist_expert))
    return result


def wrist_swap(c,episodes,predict,camera,wrist_left):
    # Use equal episode-relative rows and verified finite histories only.
    # An unavailable real prefix removes that recipient at t=0 only.
    by_row=[];groups={g:[] for g in GROUPS};values=[];changes=[];all_pairs=0
    for t in (0,8,16,24,32):
        entries=[]
        for e in episodes:
            i=e['ep']['start']+t
            if i in e['bases']:
                h,q,a=vectors(c,e,[i]);entries.append((h[0],q[0],a[0],e['ep']['group']))
        if len(entries)<2:
            by_row.append(dict(frame=t,eligible=len(entries),pairs=0,**directional([])))
            continue
        h,q,prior=[np.stack([v[j] for v in entries]) for j in range(3)]
        offsets=[wrist_offset(im[-1,1]) for im in h]
        axes=np.stack([wrist_left(z[:6].astype(float),camera) for z in q])
        bs=len(entries)
        baseline=predict(h,q,prior)[0][:,-1]
        ordered=list(permutations(range(bs),2));signed=[]
        for k in range(0,len(ordered),bs):
            a,b=np.array(ordered[k:k+bs]).T
            other=h[a].copy()
            other[:,:,1]=h[b,:,1]
            changed=predict(other,q[a],prior[a])[0][:,-1]-baseline[a]
            changes.extend(np.linalg.norm(changed,axis=1).tolist())
            for src,dst,delta in zip(a,b,changed):
                if offsets[src] is None or offsets[dst] is None or abs(offsets[src]-offsets[dst])<5:
                    continue
                lateral=float(delta[:2]@axes[src])*np.sign(offsets[src]-offsets[dst])
                groups[entries[src][3]].append(lateral);signed.append(lateral)
        all_pairs+=len(ordered);values.extend(signed)
        by_row.append(dict(frame=t,eligible=bs,visible=sum(x is not None for x in offsets),
                           pairs=len(ordered),**directional(signed)))
    return dict(pairs=all_pairs,**directional(values),all_pair_change_median_mm=med(changes),
                per_stage=by_row,by_recipient_group={g:directional(x) for g,x in groups.items()})


def score(c,split,model,H,geom,camera,wrist_left):
    model.eval()
    def predict(h,q,prev):
        return H.predict(model,'C',np.ascontiguousarray(h),q,prev)
    episodes=c.episodes(split)
    rows=[evaluate_episode(c,e,predict,geom,camera,wrist_left,split=='test') for e in episodes]
    result=dict(split=split,summary=aggregate(rows),outcomes=rows)
    if split=='test':
        result['groups']={}
        for group in GROUPS:
            z=[r for r in rows if r['group']==group]
            g=result['groups'][group]=aggregate(z)
            for key in ('recovery','visible_direction'):
                g[key]=directional([v for r in z for v in r.get(key,{}).get('samples_signed_mm',[])])
        result['wrist_swap']=wrist_swap(c,episodes,predict,camera,wrist_left)
        for r in rows:
            for k in ('recovery','visible_direction'):
                if k in r:
                    del r[k]['samples_signed_mm']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('i1_v3',type=Path)
    parser.add_argument('i1_train50',type=Path)
    parser.add_argument('--camera',type=Path,required=True)
    args=parser.parse_args()
    import b1train as bt
    bt.initialize(args.i1_v3,args.i1_train50)
    import eef4geo as geo
    from evaluate_v3 import wrist_left
    cv2.setNumThreads(1)
    out=args.run/'evaluation';out.mkdir(exist_ok=True)
    pre=read(args.run/'preflight.json')
    assert pre['verified']
    ds=bt.Dataset(args.run/'cache')
    c=Cache(args.run/'cache')
    camera=read(args.camera)
    status=read(args.run/'C'/'status.json')
    assert status['stage']=='complete' and status['steps']==16050 and status['epoch']==50
    scores=[]
    for epoch in range(5,51,5):
        weight=args.run/'C'/f'ema_{epoch:03}.pt'
        sha=digest(weight)
        assert sha==status['sha'][weight.name]
        dest=out/f'val_{epoch:03}.json'
        if dest.exists():
            result=read(dest)
            assert result['epoch']==epoch and result['weight']==sha
        else:
            model=bt.load_ema(ds,weight,pre)
            result=dict(epoch=epoch,weight=sha,**score(c,'val',model,bt.E,geo,camera,wrist_left))
            write_once(dest,result)
            del model
        scores.append(result)
    brief=[dict(epoch=r['epoch'],weight=r['weight'],**r['summary']) for r in scores]
    write_once(out/'validation_scores.json',brief)
    best=min(brief,key=lambda s:tuple(s[k] for k in RULE))
    locked=dict(epoch=best['epoch'],weight=best['weight'],rule=RULE,selection=[best[k] for k in RULE],
                validation_sha256=digest(out/'validation_scores.json'),camera_sha256=digest(args.camera))
    write_once(out/'selection.json',locked)
    dest=out/'test_results.json'
    if dest.exists():
        result=read(dest)
        assert result['locked']==locked and result['split']=='test'
    else:
        weight=args.run/'C'/f"ema_{locked['epoch']:03}.pt"
        assert digest(weight)==locked['weight']
        model=bt.load_ema(ds,weight,pre)
        result=dict(locked=locked,**score(c,'test',model,bt.E,geo,camera,wrist_left))
        write_once(dest,result)
    print(json.dumps(dict(locked=locked,summary=result['summary'],wrist_swap=result['wrist_swap']),ensure_ascii=False))


if __name__=='__main__':
    main()
