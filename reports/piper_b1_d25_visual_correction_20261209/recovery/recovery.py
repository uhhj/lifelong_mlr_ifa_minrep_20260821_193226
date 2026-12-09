"""Event-level D25 replay using untouched B1 test observations and expert kinematics."""
from pathlib import Path
from collections import Counter
import hashlib, json, sys
import numpy as np
import torch


def f(x):
    return round(float(x), 4)


def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def reversals(distance, gap, close, threshold):
    """Threshold both the outward excursion and the observed return, before closure."""
    bounds=[0,*(np.flatnonzero(gap[:close])+1),close+1]
    out=[]
    for a,b in zip(bounds,bounds[1:]):
        if b-a<3:continue
        low=peak=a
        rising=False
        candidates=[]
        for i in range(a+1,b):
            if not rising:
                if distance[i]<distance[low]:
                    low=i
                if distance[i]-distance[low]>=threshold:
                    rising=True
                    peak=i
            else:
                if distance[i]>distance[peak]:
                    peak=i
                if distance[peak]-distance[i]>=threshold:
                    candidates.append((int(low),int(peak),int(i)))
                    rising=False
                    low=i
        for j,(onset,top,confirmed) in enumerate(candidates):
            limit=candidates[j+1][0] if j+1<len(candidates) else b-1
            # End once the robot regains the pre-excursion distance, not at closure by default.
            rec=np.flatnonzero(distance[confirmed:limit+1]<=distance[onset]+1)
            end=confirmed+int(rec[0]) if len(rec) else confirmed+int(np.argmin(distance[confirmed:limit+1]))
            out.append(dict(onset=onset,peak=top,confirmed=confirmed,end=end,
                            next_onset_or_segment_end=int(limit),regained_baseline=bool(len(rec))))
    return out


def choose(bases,ev,used,offset=0):
    """Place independent eight-row blocks. Prefer the turn and an actual return."""
    a,p,e,lim=(ev[k] for k in ('onset','peak','end','next_onset_or_segment_end'))
    stages={}
    def add(name,lo,hi,want):
        available=[int(i) for i in bases if lo<=i<=hi and i+7<=lim and
                   all(abs(i-u)>=8 for u in used)]
        if available:
            row=min(available,key=lambda i:(abs(i-want),i))
            used.append(row)
            stages[name]=row
    add('turn',max(a,p-3),min(e,p+3),p+offset)
    add('outward_start',a,p-7,a)
    # Keep phase names chronological. The earliest and latest disjoint blocks
    # bound the remaining mid-return interval, if another block fits.
    add('return_early',p,e-7,p)
    add('return_end',p,e-7,e-7)
    if 'return_early' in stages and 'return_end' in stages:
        left,right=stages['return_early'],stages['return_end']
        add('return_middle',left+8,right-8,(left+right)/2)
    return sorted(stages.items(),key=lambda x:x[1])


def assess(tr,exp,current,next_measured,goal,dx):
    residual=goal-current
    d=np.linalg.norm(residual)
    if d<1e-8:raise ValueError('indeterminate target axis')
    axis=residual/d
    model=tr[-1]-current
    expert=exp-current
    m=float(model@axis);g=float(expert@axis)
    observed=d-np.linalg.norm(next_measured-goal)
    improvement=d-np.linalg.norm(tr[-1]-goal)
    ongoing=observed>=2 and g>1 and d>=5
    if m>1:
        direction='toward'
    elif m<-1:
        direction='away'
    else:
        direction='within_1mm'
    cat=None
    if ongoing:
        if m<=1:cat=direction
        elif m<g/2:cat='toward_under_half_expert'
        elif m>1.5*g:cat='toward_over_1p5_expert'
        else:cat='toward_half_to_1p5_expert'
    return dict(residual_xy=[f(v) for v in residual],distance_mm=f(d),expert_step_xy=[f(v) for v in expert],
                model_step_xy=[f(v) for v in model],feedback_step_xy=[f(v) for v in next_measured-current],
                expert_projection_mm=f(g),model_projection_mm=f(m),feedback_radial_improvement_mm=f(observed),
                model_radial_improvement_mm=f(improvement),
                feedback_direction='return' if observed>=2 else 'depart' if observed<=-2 else 'within_2mm',
                model_direction=direction,recovery_comparable=bool(ongoing),relative_amplitude=cat,
                overshot_goal_plane=bool(m>d+1),any_predicted_step_overshot_plane=bool(np.max((tr-current)@axis)>d+1),
                wrist_block_minus_jaw_px=f(dx) if dx is not None else None)


def main(project,out):
    run=project/'offline_diagnostics/b1_d_train50_20261209'
    sys.path.insert(0,str(run/'code'))
    import b1train as train
    import b1eval as v
    train.initialize(run.parent/'i1_ode_v3_bc_20261207',run.parent/'i1_train50_ode_eef_abcd_20261208')
    from evaluate_v3 import wrist_left
    camera=train.read(project/'agilex_data_tools/piper_test_console_pika_b1_full_v1/wrist_camera.json')
    weight=run/'D/ema_025.pt'
    lock=train.read(run/'evaluation/selection.json')
    assert hash_file(weight)==lock['weight'] and lock['epoch']==25
    cache=v.Cache(run/'cache')
    episodes=cache.episodes('test')
    assert {r['ep']['reverse_rank'] for r in episodes}=={103,66,59,42,34,29,21,16}
    model=train.load_ema(train.Dataset(run/'cache'),weight,train.read(run/'preflight.json'))
    model.eval()
    geom=train.E.G
    records=[]
    alignment={}
    for episode in episodes:
        ep=episode['ep'];a,b=ep['start'],ep['stop']
        q=cache.state[a:b];cmd=cache.command[a:b]
        valid=cache.gripper_valid[a:b].astype(bool);gap=cache.gap_after[a:b].astype(bool)
        close=v.events(cmd[:,6],valid,gap,3)['close']
        assert close is not None
        xy=geom.fk(q[:,:6].astype(float))[0][:,:2]
        targets=geom.fk(cmd[:,:6].astype(float))[0][:,:2]
        goal=targets[close]
        d=np.linalg.norm(goal-xy,axis=1)
        row=dict(episode=ep['episode_id'],reverse_rank=ep['reverse_rank'],group=ep['group'],
                 retained_original_row0=ep['source_rows_inclusive'][0],close=close,
                 goal_xy_mm=[f(x) for x in goal],events=[],
                 sensitivity={})
        for level in (3,5,8):
            ev=reversals(d,gap,close,level)
            row['sensitivity'][str(level)]=len(ev)
        events=reversals(d,gap,close,5)
        bases=episode['bases']-a
        used=[]
        for ev in events:
            ev=dict(ev,excursion_mm=f(d[ev['peak']]-d[ev['onset']]),
                    observed_return_mm=f(d[ev['peak']]-d[ev['end']]),windows=[])
            selected=choose(bases,ev,used)
            if selected:
                ii=np.array([i for _,i in selected])
                with torch.inference_mode():
                    paths,_,_=train.E.predict(model,'D',*v.vectors(cache,episode,a+ii))
                for (phase,i),tr in zip(selected,paths):
                    assert i+7<=close and not gap[i:i+7].any()
                    dx=v.wrist_offset(cache.images[a+i,1])
                    measurement=assess(tr[:,:2],targets[i+7],xy[i],xy[i+7],goal,dx)
                    if dx is not None and abs(dx)>=5 and q[i,6]>=60:
                        toward_block=wrist_left(q[i,:6].astype(float),camera)*(-np.sign(dx))
                        measurement['wrist_visible']=dict(
                            block_side='right' if dx>0 else 'left',
                            expert_toward_block_mm=f((targets[i+7]-xy[i])@toward_block),
                            model_toward_block_mm=f((tr[-1,:2]-xy[i])@toward_block),
                            feedback_toward_block_mm=f((xy[i+7]-xy[i])@toward_block))
                    ev['windows'].append(dict(phase=phase,row=i,raw_row=i+ep['source_rows_inclusive'][0],**measurement))
            row['events'].append(ev)
        assert all(y-x>=8 for x,y in zip(sorted(used),sorted(used)[1:]))
        for shift in (-3,0,3):
            alternate=alignment.setdefault(str(shift),[])
            used_shift=[]
            for j,ev in enumerate(events,1):
                chosen=choose(bases,ev,used_shift,shift)
                if not chosen:continue
                ii=np.array([i for _,i in chosen])
                with torch.inference_mode():
                    preds,_,_=train.E.predict(model,'D',*v.vectors(cache,episode,a+ii))
                for (phase,i),pr in zip(chosen,preds):
                    w=assess(pr[:,:2],targets[i+7],xy[i],xy[i+7],goal,None)
                    if w['recovery_comparable']:
                        alternate.append(dict(rank=ep['reverse_rank'],event=j,row=i,phase=phase,
                                         direction=w['model_direction'],amplitude=w['relative_amplitude'],
                                         overshot=w['any_predicted_step_overshot_plane']))
            assert all(y-x>=8 for x,y in zip(sorted(used_shift),sorted(used_shift)[1:]))
        records.append(row)
    all_events=[ev for row in records for ev in row['events']]
    all_windows=[w for ev in all_events for w in ev['windows']]
    scored=[w for w in all_windows if w['recovery_comparable']]
    totals=dict(episodes=len(records),episodes_with_excursion=sum(bool(x['events']) for x in records),
                events=len(all_events),events_with_blocks=sum(bool(x['windows']) for x in all_events),
                episodes_with_scored_return=sum(any(w['recovery_comparable'] for e in r['events'] for w in e['windows']) for r in records),
                events_with_scored_return=sum(any(w['recovery_comparable'] for w in e['windows']) for e in all_events),
                windows=len(all_windows),comparable_windows=len(scored),relative_amplitude=dict(Counter(w['relative_amplitude'] for w in scored)),
                overshot_goal_plane=sum(w['overshot_goal_plane'] for w in scored),
                any_step_overshot_plane=sum(w['any_predicted_step_overshot_plane'] for w in scored))
    assert len(alignment['0'])==totals['comparable_windows']
    sensitivity={shift:dict(covered_events=len({(w['rank'],w['event']) for w in rows}),windows=len(rows),
                    directions=dict(Counter(w['direction'] for w in rows)),
                    amplitudes=dict(Counter(w['amplitude'] for w in rows)),overshot=sum(w['overshot'] for w in rows),
                    details=rows) for shift,rows in alignment.items()}
    result=dict(checkpoint_sha256=lock['weight'],units='mm; XY in robot base',thresholds=dict(reversal_mm=5,
                return_tolerance_mm=1,net_return_mm=2,expert_projection_mm=1,min_residual_mm=5,
                meaningful_projection_mm=1,under_ratio=.5,large_ratio=1.5,overshoot_margin_mm=1),
                timing='retained episode-local row i through i+7, all outcome windows disjoint within an episode',
                event_rule='Qualify after both observed excursion and return cross 5 mm; stop once regained pre-excursion distance to within 1 mm or at deepest return before next excursion/segment end.',
                direction_scope='Fixed expert TCP at first sustained expert close. Radial tracking does not identify physical block motion or closed-loop success.',
                totals=totals,episodes=records,peak_anchor_shift_frames=sensitivity)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(totals),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
