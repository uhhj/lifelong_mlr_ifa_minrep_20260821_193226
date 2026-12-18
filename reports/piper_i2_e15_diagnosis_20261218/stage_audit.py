"""Isolate the effect of using a different previous-intent stream in the existing phase estimator."""
from archived import *
import torch,cv2
from functools import lru_cache
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
from i2_m6 import repair
from i2_m6_motion import split_goal
import i2_cube_m3 as cube
from i1_eef_ik import fk
z=np.load(CHAIN/'field_private.npz')
logged=np.load(COMBO/'phases_private.npz')
refs=read(CHAIN/'comparison.json')
def diff(t,a,b):return rounded((int(t[b])-int(t[a]))/1e6)
def demo_timing():
    sys.path.insert(0,str(JAW))
    from jaw import targets
    es=targets('train')[-1]
    marks=[m for m in read(CACHE.parent/'variants/J/phase_marks.json')if m['split']=='train']
    state=np.load(CACHE/'state.npy')
    tm=np.load(CACHE/'stamps_ns.npy')
    assert len(es)==len(marks)==50
    out={}
    for h,tag in [(0,'handle'),(2,'block')]:
        rows=[]
        for (k,e,_),m in zip(es,marks):
            c,j,b=map(int,e[h:h+3])
            assert m['start']<=c<j<b<m['stop']
            point=fk(state[j:b+1,:6].astype(float))[0]
            reached=first_pair(tm[j:b],(state[j:b,6]-state[j,6])>=1)
            label_c=m['close']if h==0 else m['second'][0]
            label_j=m['release']if h==0 else m['second'][4]
            label_b=m['second'][0]if h==0 else m['push']
            rows.append(dict(close_offset=int(label_c)-c,open_offset=int(label_j)-j,
                next_offset=int(label_b)-b,release_change=None if reached is None else rounded(np.linalg.norm(point[reached]-point[0])),
                open_to_next=diff(tm,j,b),at_500=rounded(np.linalg.norm(point[min(len(point)-1,15)]-point[0]))))
        out[tag]={k:dist([x[k]for x in rows])for k in rows[0]}
    return out
def decode(probs,stage):
    g=[];prev=55
    for p,k in zip(probs.argmax(-1),stage):
        label=p[{55:2,5:0,30:1}[prev]]
        if label==0:prev=split_goal(5,prev,int(k),30)
        elif label==2:prev=55
        g.append(prev)
    return np.asarray(g)
def assess(pred,actual,stages,g,first):
    k=first
    prior=pred[:k]!=55
    starts=np.flatnonzero(prior&~np.r_[False,prior[:-1]])
    s0=int(np.sum(stages[starts]==0))
    return dict(early_starts=len(starts),stage0_starts=s0,stage_at_ref=int(stages[k]),
        stage0_frames=int(np.sum((stages[:k]==0)&prior)),early_frames=int(np.sum(prior)),
        target_changes=int(np.sum(pred!=actual)),changed_after=int(np.sum(pred[k:]!=actual[k:])))
@torch.inference_mode()
def main():
    validate();torch.set_num_threads(1);cv2.setNumThreads(1)
    p=next(v for v in read(station/'profiles.json').values() if v.get('incremental_i2'))
    c=p['cube_m3'];path=station.parent/c['path']
    assert all(sha(path/k)==v for k,v in c['sha256'].items())
    hd=cube.Candidate(path)
    paths=list(map(Path,sys.argv[2:]))
    details=read(ROOT/'response.json')['field']
    results=[]
    for i,a,h in get_logs(paths):
        folder=paths[i].with_suffix('')
        @lru_cache(maxsize=32)
        def rgb(name):
            im=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2)).transpose(0,3,1,2)
        hd.reset()
        raw=z[f'base{i}']<50
        g=z[f'g{i}'];first=int(boundaries(g)[0])
        probs=z[f'chain{i}']
        actual=goals(refs['chain'][i])
        ref_hist=[];own=[];st=[];alt=[];alt_goals=[];last=55
        for n,obs in enumerate(h):
            src=np.stack([rgb(f['images']['model'])for f in obs['window']])
            q=np.asarray(obs['plan']['state_rows'],np.float32)
            if hd.uv is None:
                points=np.array([cube.top(v[0])for v in src])
                good=points[np.isfinite(points).all(1)]
                hd.uv=np.median(good,axis=0)if len(good)else hd.norm['uv']
            goal=(cube.design(hd.uv[None])@hd.norm['beta'])[0]
            def phase(history):
                v=cube.features(src,repair(q.copy()),goal,history[-48:])
                x=torch.as_tensor((v-hd.norm['center'])/hd.norm['scale'],dtype=torch.float32)
                return int(hd.head(x)[8:17].argmax())
            st.append(phase(ref_hist));alt.append(phase(own))
            ref_hist.append(bool(raw[n]))
            # Causal fork: prior target for the head and prior close intent for stage.
            choice=int(probs[n,{5:0,30:1,55:2}[last]].argmax())
            if choice==0:last=split_goal(5,last,alt[-1],30)
            elif choice==2:last=55
            own.append(bool(last!=55))
            alt_goals.append(last)
        st=np.asarray(st);alt=np.asarray(alt)
        assert np.array_equal(st,logged[str(i)]) and np.array_equal(decode(probs,st),actual)
        other=decode(probs,alt)
        assert np.array_equal(other,alt_goals)
        self_consistent=bool(np.array_equal(other==55,actual==55))
        row=dict(i=i,n=len(st),same_open_path=self_consistent,stage_changes=int((st!=alt).sum()),
            history_differences=int((np.asarray(own)!=raw).sum()),
            orig=assess(actual,actual,st,g,first),replaced=assess(other,actual,alt,g,first))
        row['raw_history_disagreements']=int(np.sum((actual!=55)!=raw))
        row['changed_binary']=int(np.sum((other==55)!=(actual==55)))
        row['changed_targets']=int(np.sum(other!=actual))
        if i>=3:
            point=fk(np.asarray([r['q'][:6]for r in a],float))[0]
            t=np.array([r['stamp']for r in a])
            for name,(c,j,b) in profile(boundaries(g)).items():
                key='cube'if name=='block'else name
                r=details[i][name];v=r['chain']
                u=v['reversed_at']
                reach=first_pair(t[j:b],z[f'q{i}'][j:b]-z[f'q{i}'][j]>=1)
                assert reach!=None
                ph=dict(release_motion=rounded(np.linalg.norm(point[j+reach]-point[j])),
                    at_500=rounded(np.linalg.norm(point[j+15]-point[j])),release_to_next=diff(t,j,b),
                    ref_close_stage=int(st[c]),ref_release_stage=int(st[j]),
                    close_history_errors=int((raw[j:j+reach]!=(actual[j:j+reach]!=55)).sum()),
                    ref_close_next=int(st[b]),cmd_stage=int(alt[b]),
                    stable_target=bool(np.all(actual[c+(18 if name=='handle' else 15):j]==(5 if name=='handle'else 30))))
                if v['qualifies'] and u!=None:
                    n=j+u
                    ph['reclose']=[int(st[n]),int(alt[n]),int(actual[n]),int(other[n]),diff(t,n,b),
                         rounded(np.linalg.norm(point[n]-point[j])),rounded(np.linalg.norm(point[n]-point[b]))]
                target=5 if name=='handle' else 30
                ready=c+(18 if name=='handle'else 15)
                ph['fork']={}
                for variant,path in [('raw',actual),('own',other)]:
                    win=path[j:min(b,j+45)]
                    opened=np.flatnonzero(win==55)
                    ph['fork'][variant]=dict(hit=bool(np.any(path[c:ready]==target)),
                        held=int(np.sum(path[ready:j]==target)),length=int(j-ready),
                        has_open=bool(len(opened)),reclose=bool(len(opened)and np.any(win[opened[0]:]!=55)),
                        wrong_width=int(np.sum((path[ready:j]!=55)&(path[ready:j]!=target))))
                row[name]=ph
        results.append(row);print(i,row['stage_changes'],self_consistent)
    dump('stage_audit.json',dict(rows=results,demos=demo_timing()))
    print('done')
if __name__=='__main__':main()
