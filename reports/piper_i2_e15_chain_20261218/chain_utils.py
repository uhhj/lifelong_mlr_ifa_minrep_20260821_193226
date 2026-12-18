"""Temporal fine-tuning and scoring helpers for the frozen E15 features."""
import sys
from pathlib import Path
HERE_SEQ=Path(__file__).resolve().parent
PARENT=HERE_SEQ.parent/'i2_e15_recovery_20261218'
sys.path.insert(0,str(PARENT))
from fit import *
def dump(name,obj):
    (HERE_SEQ/name).write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
def audit():
    verify()
    assert sha(PARENT/'recovery.pt')=='9134852d17bd14d84b29c2b5e503bd9dd6e282b52721b276a3a4d69750302fb2'
    assert read(PARENT/'selection.json')['best']['epoch']==14
    for k,h in {"fit.py":"f8fe01f2b4aafd716d877c0f4ee2dff4d0e702120c33f4d6fbe647b31326b3b1","recovery_inputs.py":"14fa638905ba9cbd2132eb52476f88144919015308aa039eee8d4d602d94a194","head.py":"ad3a70d1f29478ce89313dc596818360cd6519624ad3f7a3bce117e416fe9f29","train_stale.pt":"a7fadf0611d83145381362a892c580db3401e81677dc4e6f7df258c16fac9141","val_stale.pt":"ccc062f2fbba75e9c2b50fba7b42e656560c982475d624d61454adee5a70db15"}.items():
        assert sha(PARENT/k)==h

def selected():
    path=HERE_SEQ/'chain.pt'
    assert sha(path)==read(HERE_SEQ/'selection.json')['sha256']
    ck=load(path)
    assert ck['base']==PIN and ck['parent']==sha(PARENT/'recovery.pt')
    m=Recovery(len(ck['mu']))
    m.load_state_dict(ck['weights'],strict=True)
    return m.requires_grad_(False).cuda().eval(),ck['mu'].cuda(),ck['sd'].cuda()

def score_chain(prob,d,ids,frozen):
    stats=evaluate_head(prob,d,ids,frozen)
    pred=roll(prob.argmax(2),d)
    passed=[];full=[];approach=[];reverse=[];grasp=[];steady=[]
    for k,e,_ in d['es']:
        r=d['j'][k];a=pred[k];ok=d['ok'][k]
        good=[]
        for h in (0,2):
            c,j,b=e[h:h+3];obj=h//2
            before=ok&(r>=c-30)&(r<c)
            early=before.any() and (a[before]==2).all()
            take=np.flatnonzero(ok&(r>=c)&(r<c+12)&(a==obj))
            give=np.flatnonzero(ok&(r>=j)&(r<j+12)&(a==2))
            valid=bool(len(take) and len(give))
            if valid:
                mask=ok&(r>=r[take[0]])&(r<r[give[0]])
                post=ok&(r>=r[give[0]])&(r<min(b-6,j+45))
                valid=bool(mask.any() and post.any() and (a[mask]==obj).all() and (a[post]==2).all())
            approach.append(int(early));grasp.append(int(len(take)>0))
            steady.append(int(valid));good.append(int(valid and early))
            changes=np.diff((a[ok&(r>=c-30)&(r<min(b-6,j+45))]==2).astype(int))
            reverse.append(int(np.count_nonzero(changes)>2))
        passed.extend(good);full.append(int(all(good)))
    totals=dict(episodes=sum(full),segments=sum(passed),correct_after_close=sum(steady),
        approach=sum(approach),grasp=sum(grasp),extra_switch=sum(reverse),n=len(full))
    # Complete episodes and individual object chains receive half the score.
    score=(.25*np.mean(full)+.25*np.mean(passed)+.10*np.mean(steady)+.10*np.mean(approach)
           +.15*stats['recovery']+.10*stats['event_f1']+.05*(1-np.mean(reverse)))
    stats.update(chain=totals,chain_score=float(score))
    return stats
