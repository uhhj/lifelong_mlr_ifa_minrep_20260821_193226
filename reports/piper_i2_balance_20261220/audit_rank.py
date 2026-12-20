"""Development-only ranking and sensitivity statistics. Does not inspect test data.
The weighted sum is an engineering preference, not a hypothesis test. None of
these coefficients, labels or outcomes is available in the prediction code.
"""
from selection import *
import numpy as np
def details(name):
    ref=get('pose_fit_plan')['before']if name=='aligned'else get(name+'_done')['metrics']
    d=get(name+'_field')
    first=board(d)
    parts=breakdown(first);score=sum(parts.values())
    v=np.load(D/(name+'_private.npz'))
    def hold(key):return np.vstack([v['r%d_gripped_'%i+key]for i in range(5)])
    a=hold('path')[:,:,2]
    x=a[:,-1]
    p=v['r3_slip_sent'][:,-1,1]
    move=v['r3_slip_path'][:,-1,1]
    real=ref['empty'];past=ref['response']['history']['six']
    assert real['n']==12 and len(p)==len(move)==45 and len(x)==212
    g=dict(valid_push=int(round(real['push']*12)),valid_drag=int(round(real['strong']*12)),valid_norm=real['norm'],
          valid_max90=real['p90'],valid_late=ref['late']['shift'],valid_near=ref['app']['shift'],
          valid_drop=round(250*past['down']),valid_up=round(250*past['up']),valid_straight=round(250*past['direct']),
          down3=int(sum(x< -3.)),up3=int(sum(x>3.)),under2=float(above_np(-x-2.).mean()),
          slope3=int(sum(p>3.)),back3=int(sum(move< -3.)),back_width=float(above_np(-move-2).mean()),
          peak_flow=int(sum(move>2.)),worst=float(-a.min()),any_down=int(sum(a.min(1)< -2.)),
          max_out=float(-move.min()),out_mean=float(-move.mean()),plateau=ref['natural']['strong'])
    # Report the initial preference and a stress-aware preference separately.
    # Retain whole counts and actual tail amplitudes both on historical data
    # and development records. Do not penalize mere overlap as independent trials.
    reality=.26*(g['valid_push']+g['valid_drag'])+.34*g['valid_norm']+.15*g['valid_max90']+.018*(
       g['valid_drop']+g['valid_up'])+.012*(250-g['valid_straight'])+.45*g['valid_near']+.35*g['valid_late']
    worst=.13*g['down3']+.10*g['up3']+3.55*g['under2']+.13*g['worst']+.046*g['any_down']+(
      .09*above(first['up']-21)+.1*above(first['down']-14))
    transit=.065*g['slope3']+.052*g['back3']+.066*g['max_out']+.57*g['back_width']+(
      .135*above(first['out_end']-16)+.1*above(first['push_cmd']-21))
    new_score=score+reality+worst+transit
    return dict(first,parts=parts,score=score,detail=g,penalties=dict(history=reality,vertical=worst,motion=transit),
               balanced=new_score)
def above_np(v):return np.maximum(v,0.)
def rank():
    return sorted((details(p.stem[:-6])for p in sorted(D.glob('*_field.json'))),key=lambda r:r['balanced'])
if __name__=='__main__':
    table=rank()
    for r in table[:int(sys.argv[1])if len(sys.argv)>1 else 8]:
        g=r['detail']
        print(r['name'],round(r['balanced'],3),[r[t]for t in ['down','up','side','out','straight','m7_down','push_cmd','out_end']],
              [g[t]for t in ['down3','up3','slope3','back3','valid_push','valid_drop']],round(r['pre_x'],2))
