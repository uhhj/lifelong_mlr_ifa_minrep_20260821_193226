"""Consistent development comparison across variants.
The six replay traces are development evidence, not an untouched test split.
None of these statistics is available to the policy or used by any controller."""
from pathlib import Path
import json,math,hashlib,sys,datetime
D=Path(__file__).resolve().parent
def get(k):return json.loads((D/(k+'.json')).read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def above(v):return max(v,0.)
def board(full):
    n=full['name'];a=full['approach']
    tr=full['trials']
    e=full['dynamic']['empty'];d=full['dynamic']['hold']
    m=full['dynamic']['m7']
    r=full['fixed']['empty'];u=full['fixed']['hold']
    q=e['command'];j=e['measured'];s=d['measured'];ref=m['measured']
    pre=tr[3]['metrics']['before'];wr=[v['metrics']['before_pred']for v in tr if 'before_pred'in v['metrics']]
    raw=pre['raw'];fixed=pre['fixed'];carried=pre['carried']
    risk=tr[4]['dynamic']['gripped']['measured']
    row=dict(name=n,step=full['step'],mode=full['mode'],n=full['total'],approach=a['pre_forward'],
       lift=a['pre_up5'],positive=a['positive'][0],negative=a['negative'][0],
       app_drift=sum(x['near']['mean_change']*x['near']['pre_forward']for x in tr[:5])/576.,
       down=s['down'],up=s['up'],side=s['side'],out=s['out'],straight=s['straight'],mean_out=-s['mean'][1],
       down_peak=-s['min'][2],z90=s['p90'][2],z_mae=s['absolute'][2],
       x90=s['p90'][0],x_mae=s['absolute'][0],down5=risk['down'],z90_5=risk['p90'][2],
       up12=sum(t['dynamic']['gripped']['measured']['up']for t in tr[:2]),
       rest_down=d['rest']['down'],rest_up=d['rest']['up'],rest_out=d['rest']['out'],
       alternate_down=d['fitted']['down'],alternate_up=d['fitted']['up'],
       raw_down=u['raw']['down'],raw_up=u['raw']['up'],predict=u['raw']['out'],
       matches=u['fixed']['down'],continuous=u['carried']['down'],command_down=d['command']['down'],
       empty_raw_push=r['raw']['push'],empty_raw_drag=r['raw']['out'],empty_side=r['raw']['side'],
       empty_raw_norm=r['raw']['avg_distance'],push_cmd=q['push'],out_cmd=q['out'],push_end=j['push'],out_end=j['out'],
       push_peak=q['max'][1],pull_peak=-q['min'][1],empty_cmd_abs=q['absolute'][1],empty_end_abs=j['absolute'][1],
       empty_end_down=j['down'],empty_end_up=j['up'],empty_cmd_side=q['side'],empty_end_side=j['side'],
       pre_x=raw['peak'][0],pre_x_fixed=fixed['peak'][0],pre_x_loop=carried['peak'][0],
       pre_max=max(w['raw']['peak'][0]for w in wr),pre_x15=max(t['metrics']['before']['raw']['peak'][0]for t in [tr[0],tr[5]]),
       m7_down=ref['down'],m7_up=ref['up'],m7_side=ref['side'],m7_out=ref['out'],m7_straight=ref['straight'],
       m7_mean=-ref['mean'][1],m7_loop=tr[5]['carried'])
    return row

def breakdown(r):
    # Equal units across candidates within each term. Weight the three target
    # failures while charging for reversals and downstream degradation.
    aim=.4*above(576-r['approach'])+.4*r['lift']+.55*above(18-r['positive'])+.55*above(46-r['negative'])+.57*r['app_drift']
    retention=(.23*above(197-r['out'])+.06*above(136-r['straight'])+.075*above(227-r['predict'])+
           .55*above(10.8-r['mean_out'])+.26*above(65-r['m7_out'])+.12*above(30-r['m7_straight']))
    z=(.19*r['down']+.125*r['up']+.116*r['down5']+.05*r['up12']+.19*r['z90']+.30*r['z_mae']+
       .10*r['z90_5']+.07*r['down_peak']+.08*r['rest_down']+.08*r['rest_up']+.08*(r['raw_down']+r['raw_up'])+
       .043*r['alternate_down']+.025*r['alternate_up']+.12*r['m7_down']+.07*r['m7_up'])
    x=(.042*r['side']+.045*r['m7_side']+.32*r['x_mae']+.18*r['x90'])
    miss=(.19*r['push_cmd']+.22*r['out_cmd']+.22*r['push_end']+.12*r['out_end']+.34*(r['empty_raw_push']+r['empty_raw_drag'])+
         .34*r['empty_raw_norm']+.27*r['empty_cmd_abs']+.18*r['empty_end_abs']+.09*max(r['push_peak'],r['pull_peak'])+
         .041*(r['empty_end_down']+r['empty_end_up'])+.04*(r['empty_end_side']+r['empty_cmd_side']))
    side=(.65*r['pre_x']+.34*r['pre_x_fixed']+.31*r['pre_x_loop']+.28*r['pre_x15']+.26*r['empty_side'])
    return dict(approach=aim,retention=retention,vertical=z,lateral=x,slip=miss,release=side)
def compute():
    rows=[]
    for p in sorted(D.glob('*_field.json')):
        r=board(json.loads(p.read_bytes()))
        parts=breakdown(r)
        r.update(parts=parts,score=sum(parts.values()))
        assert math.isfinite(r['score'])
        rows.append(r)
    return sorted(rows,key=lambda r:r['score'])
def show(r):
    print(r['name'],round(r['score'],2),' '.join(str(round(r[t],2))for t in ['down','up','side','out','straight','m7_down','m7_out',
       'empty_raw_push','push_cmd','out_cmd','push_end','out_end','pre_x','pre_x_fixed','pre_x_loop']))
if __name__=='__main__':
    rows=compute()
    for r in rows[:int(sys.argv[1])if len(sys.argv)>1 else None]:show(r)
