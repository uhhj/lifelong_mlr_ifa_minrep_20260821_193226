"""Offline public audit in the standard library. Does not require private model files."""
import hashlib
import json
import math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):
    return json.loads((D/(name+'.json')).read_bytes())
def close(a,b):
    assert math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-9),(a,b)
def parts(r):
    # Equal task definitions across families; penalties are descriptive
    # choices for offline model comparison. No term is used at runtime.
    def straight(row):
        n,d,x,u,y,ok,avg,ab=row
        return (1.45*d+1.04*u+.6*x+.9*(n-y)+.55*(n-ok))/n+.066*ab[2]+.032*ab[0]
    def residual(row):
        n,d,x,u,y,ok,avg,ab=row
        return (1.25*y+.43*x+.72*(u+d))/n+.11*ab[1]+.052*(ab[0]+ab[2])
    a=r['approach']
    vs=2.45*(max(0,46-a['negative'])/55+max(0,18-a['positive'])/23)
    vs+=1.9*(576-a['forward']+a['lift'])/576
    vs+=.11*r['before']+.06*r['after']
    maintain=.44*straight(r['successful'])+.19*straight(r['rest_reference'])+1.-r['reference'][0]/r['reference'][1]
    action=.48*straight(r['hold']['raw'])+.38*straight(r['hold']['matched'])+.22*straight(r['hold']['carried'])
    trajectory=.86*straight(r['loaded'])+.36*straight(r['against_lag'])+.73*straight(r['rest'])
    off=.74*residual(r['empty'])+.24*residual(r['lost'])+.32*residual(r['sent'])+.43*residual(r['rest_lost'])
    off+=.062*r['archived']
    return dict(approach=vs,reference=maintain,motion=action,trajectory=trajectory,empty=off)

def total(rows):
    return [sum(c)for c in zip(*(r[:6]for r in rows))]
def main():
    assert __debug__
    p=read('provenance')
    ledger=read('data')
    data=ledger['ledger']
    checkpoint=p['lock']
    winner=checkpoint['choice']
    assert p['station_ok'] and not p['installed'] and not p['hardware_calls']
    assert data['baseline']==checkpoint['parent']==p['bundle']['parent']
    assert data['steps']==1800 and data['jaw_epoch']==13 and data['targets']==[5,30,55]
    assert data['jaw']==p['bundle']['jaw']==p['verification']['jaw'] and data['seconds']==30
    assert p['bundle']['weight']==p['verification']['weight']
    assert len(p['code'])==p['scripts_checked']
    for entry,sig in p['code'].items():
        path=D/entry
        assert path.parent==D and path.suffix=='.py'
        raw=path.read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(raw).hexdigest()==sig,entry
        compile(raw,entry,'exec')
    assert p['code']['offline_adapter.py']==p['bundle']['adapter']
    assert sorted(p['code'])==sorted(x.name for x in D.glob('*.py')if x.name!='review.py')
    split=data['split']
    assert [(split[s]['episodes'],split[s]['windows']) for s in ['train','val','test']]==[(50,21150),(8,3408),(8,3321)]
    hist=data['historical']
    fields={r['source']for r in data['archive']}
    assert len(fields)==6 and fields.isdisjoint(hist['train']+hist['val'])
    assert set(hist['train']).isdisjoint(hist['val'])
    index=read('training')
    plans=ledger['plans']
    assert len(index)==36 and sum(v['updates']for v in index.values())==64800
    for family,plan in plans.items():
        assert plan['passed'] and plan['initial']=='baseline' and plan['steps']==1800
        for k in plan['arms']:
            a=index[k]
            assert a['family']==family and a['updates']==plan['steps'] and a['smoke']
            assert a['step']%plan['interval']==0 and 0<a['step']<=plan['steps']
        assert plan['winner']==min(plan['arms'],key=lambda k:index[k]['score'])
    cost=read('ranking')
    records={}
    for n in range(1,5):
        rows=read('comparisons_'+str(n))
        assert not set(records)&set(rows)
        records.update(rows)
    assert set(cost)==set(records)==set(index)|{'rail'}
    for k,r in records.items():
        v=parts(r)
        for term in v:close(v[term],cost[k]['terms'][term])
        close(sum(v.values()),cost[k]['original_cost'])
        close(sum(v.values())+.045*cost[k]['peak']+.065*cost[k]['p90'],cost[k]['combined'])
    order=sorted(cost,key=lambda k:cost[k]['combined'])
    assert [cost[k]['order']for k in order]==list(range(1,len(order)+1))
    assert winner==order[0]==p['bundle']['name']
    assert checkpoint['head']==index[winner]['weight']==p['bundle']['head']
    assert checkpoint['step']==p['bundle']['step']==index[winner]['step']
    a=read('trials')
    assert a['orthogonal_max_error']<1.e-9
    rows=a['trials']
    checks=p['verification']['records']
    assert len(rows)==len(checks)==6 and sum(r['n']for r in rows)==1832
    for i,(v,t)in enumerate(zip(rows,checks)):
        assert v['id']==t['trial']==i and v['n']==t['rows']==data['archive'][i]['n']
        assert data['archive'][i]['source']==t['record'] and data['archive'][i]['inputs']==t['inputs']
        assert t['max_error']<1.e-10 and t['motion_embedding']==t['original_embedding']==0
        assert all(t[k]for k in ['stage','jaw','component','dispatch_jaw'])
        assert set(v['goals'])<={5,30,55}
    motion=read('one_step')
    reboot=read('updates')
    multi=read('response')
    track=read('trajectory')
    jaw=read('perception')
    assert jaw['held']['index']==split['test']['sha'] and jaw['held']['at']>=checkpoint['at']
    assert jaw['precision']['legacy_delta']<1.e-5
    for name,role in [('rail','rail'),(winner,'candidate')]:
        pairs=motion[role]
        for key in ['raw','matched','carried']:
            for m in ['gripped','closing']:
                slices=[r[role]['slices'][m][key] for r in rows[:5]]
                assert total(slices)==pairs['hold' if m=='gripped'else 'closing'][key][:6]
            assert rows[3][role]['slices']['slip'][key]==pairs['empty'][key]
            assert rows[5][role]['slices']['gripped'][key]==pairs['reference'][key]
        for direction in ('positive','negative'):
            assert sum(r[role]['near'][direction][0]for r in rows[:5])==records[name]['approach'][direction]
        h=reboot[name]['fresh']
        for key in ['measured','command']:
            assert total([r[key]for r in h['trials'][:5]])==h['hold'][key][:6]
            assert h['reference'][key]==h['trials'][5][key]
            for group,segment in [('hold','five'),('empty','empty'),('reference','m7')]:
                b=track['sensitivity'][name]['roles'][segment][key]
                a2=b['limits']['2']
                assert [b['n'],*(a2[c]for c in ('down','side','up','out','straight'))]==h[group][key][:6]
        assert records[name]['loaded']==multi['simulation']['paired_6']['hold'][role][0]
        assert records[name]['rest']==reboot[name]['rest']['total']['hold'][0]
        assert records[name]['empty']==pairs['empty']['raw']
        assert records[name]['hold']==pairs['hold']
        assert track['long'][name]['6']['refreshed_paired']==h['onset']['sensor']['last']
        test=jaw['held']['results'][role]
        n=sum(r['n']for r in test['episodes'])
        assert n==3321 and len(test['episodes'])==8
        assert abs(sum(r['vs_command_mm']*r['n']for r in test['episodes'])/n-test['arm']['all']['vs_command_mm'])<1.e-5
    d=jaw['swap']['slip']['substitution']
    assert d['rail']['5']==d['rail']['12']
    assert d[winner]['5']['pull']==0 and d[winner]['12']['pull']==45
    print('PASS',len(p['code']),'code hashes,',len(index),'training candidates, 64800 updates')
    print('PASS paired counts, gripper equality, 1832 windows, 212 hold and 45 slip segments')
    print('PASS ranking and held-out counts',winner,checkpoint['step'])
if __name__=='__main__':main()
