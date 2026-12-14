"""Sensitivity only: change gripper feedback following an offline release.
Replay using a measured opening profile. All camera pixels and six actual joints
remain fixed. This is not a closed-loop drawer simulation.
"""
import torch
from core import *


def response(station):
    # From the second field trial, align the final 55 command with stable opening.
    a,b,c=get(select(station)[1])
    j=max(i for i,y in enumerate(b) if y['pika_write_sent'] and y['pika_target_mm']==55)
    stamp=np.array([x['stamp']-c[j]['stamp'] for x in c[j:]])
    gap=np.array([x['q'][6] for x in c[j:]])
    frac=(gap-gap[0])/(55.-gap[0])
    return stamp,frac


@torch.inference_mode()
def main(station):
    setup(station)
    from finish import FinishPredictor
    torch.set_num_threads(2)
    model=FinishPredictor(profile(station))
    xp,yp=response(station)
    out=[]
    for e,f in zip(read(ROOT/'final.json'),select(station)):
        if not e['band'] or not e['new'].get('first_release'):
            continue
        model.reset_history()
        start=None
        steps=[]
        goals=[]
        for j,item,b,args in archive(f):
            _,query,stamps,_=args
            if start is not None:
                def with_gap(q,s):
                    if q is None or s<=start:
                        return q
                    return list(q[:6])+[float(width+(55.-width)*np.interp(s-start,xp,yp))]
                query['q']=with_gap(query['q'],item['stamp'])
                query['state_rows']=[with_gap(q,s) for q,s in zip(query['state_rows'],stamps)]
                query['previous_sent']=list(query['previous_sent'][:6])+[goals[-1]]
            pred=model.predict_window(*args)
            goals.append(pred[-1])
            if start is None and pred[-1]==55 and 5 in goals:
                assert j+1==e['new']['first_release']
                start=item['stamp']
                width=item['q'][6]
            if start is not None and model.trace['recomputed']:
                delta=xyz(model.chunk[-1])-xyz(query['q'])
                steps.append([j+1,r(query['q'][6]),vec(delta),model.trace['policy_stage']])
                if len(steps)==6:
                    break
        full=[d for _,w,d,stage in steps if w>=50 and stage=='post'][:3]
        out.append(dict(run=e['run'],blocks=steps,goals=events(goals),
            mean_after_wide=vec(np.mean(full,axis=0)) if full else None))
        print(e['run'],out[-1]['mean_after_wide'],out[-1]['goals'])
    save(ROOT/'retreat_response.json',out)

if __name__=='__main__':main(Path(sys.argv[1]))
