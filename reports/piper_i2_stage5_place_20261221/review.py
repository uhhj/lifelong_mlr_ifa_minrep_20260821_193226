"""Standalone verification of the lightweight public evidence. Does not load any private record."""
from pathlib import Path
import hashlib,json,math,statistics,ast
ROOT=Path(__file__).resolve().parent
def read(k):
    return json.loads((ROOT/(k+'.json')).read_text(encoding='utf-8'))
def near(a,b,eps=2.e-6):
    assert abs(a-b)<eps,(a,b)
def main():
    assert __debug__
    v=read('provenance');t=read('training');f=read('episodes');h=read('heldout')
    sim=read('proxy');response=read('response')['cases'];osc=read('oscillation')
    assert v['offline']and v['unchanged'] and v['station']['station_files']==207
    assert v['station']['settings']==[5,30,55,30,'pika_usb17']
    assert len(v['originals'])==10 and len(set(v['originals'].values()))==10
    for fn,sha in v['code'].items():
        src=(ROOT/fn).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(src).hexdigest()==sha,fn
        ast.parse(src)
    for key,n,count in [('train',50,9481),('val',8,1449),('test',8,1500)]:
        s=v['splits'][key]
        assert s['episodes']==n and s['windows']==s['valid']+s['masked']
        assert s['usable']==count==sum(s['stage_count']) and count<s['valid']
    assert v['feedback']['raw']==v['feedback']['with_mm']==23698
    assert not v['feedback']['with_current_or_effort']
    assert t['source']=='val'and len(t['runs'])==len(set(q['family']for q in t['runs']))==19
    assert all(a['smoke']==12 and a['batch']==768 and a['updates']==2400 and a['parameters']==96868 for a in t['runs'])
    assert sum(a['updates']for a in t['runs'])==t['updates']==45600
    assert len(t['ranks'])==t['shortlist']==45 and t['count']==152
    best=max(t['ranks'],key=lambda a:a['score'])
    assert best['tag']==t['selection']['tag']=='quiet'and best['step']==t['selection']['step']==2100
    assert t['selection']['sha']==v['head']
    near(best['score'],t['selection']['criteria'])
    z=f['series'];assert [r['n']for r in z]==[714,810,704]
    for j,(e,b)in enumerate(zip(z,osc['cases'])):
        assert b['index']==j==e['index']
        q=e['checked']
        assert q['jaw_same']and e['jaw_mismatch']==0 and q['dispatch']==dict(ok=True,n=e['n'])
        assert e['independent']['dft']<1.e-7 and e['independent']['old_error']<1.e-8
        assert max(q[k] for k in ['base','stream','native'])<1.e-5
        assert 0<e['before']<e['grasp']<e['archived_indices'][0]
        for group in b['values'].values():
            for r in group.values():
                assert len(r['joints'])==6
                near(math.sqrt(sum(i*i for i in r['joints'])),r['total_deg'])
        for section in ['grasp','payload']:
            a=b['values'][section];old=a['parent'];new=a['emulated']
            if j<2:assert new['x']<old['x'] and new['total_deg']<old['total_deg']
            if j<2 and section=='grasp':assert all(t<v for t,v in zip(new['joints'],old['joints']))
        if j==2:continue
        step=response[j]
        assert step['fit']['end']==e['grasp']
        n=e['archived_indices'][1]-e['archived_indices'][0]
        assert e['directions']['parent']['toward']==0 and e['directions']['final']['toward']==n
        assert step['new']['toward']==step['new']['n']==n and step['old']['toward']==1
        assert step['new']['ordered']==[2,3][j]
        for a in step['offset']:
            assert a['n']==n and a['faults']==0 and a['proposed_toward']==n and a['better']==n
        assert e['decisions']['proposed']['open']is None and e['decisions']['proposed']['hold30']==n
        assert e['diagnostics']['reached50']is None and e['diagnostics']['positive_mm']is None
        branch=e['counterfactual']
        assert sum(branch[k]['n']for k in ['open_prefix','remain'])==e['n']-branch['forced']-1
        for k in ['open_prefix','remain']:
            assert branch[k]['n']==branch[k]['hold']and branch[k]['pre_lift']==branch[k]['departure']==0
    a=f['markers'];assert a['request']==474 and a['clear']==499 and a['leave']==501 and a['up3']==502 and a['stop']==523
    assert a['request']==z[2]['decisions']['archive']['open']==z[2]['decisions']['proposed']['open']
    assert z[2]['decisions']['parent']['open']==478 and a['observed_release_by']<a['leave']
    near(a['since_image'],a['secs_leave']-a['secs_499'])
    near(a['pre_3d_rms'],f['matched_m7']['new']['all_wait']['rms'])
    for sp in ['val','test']:
        n=h[sp]['summary']['new'];episodes=h[sp]['episodes']
        assert n['n']==len(episodes)==n['request']==n['no_reclose']==n['lift']==8
        assert sum(r['before_motion'] for r in episodes)==n['before_motion']
        assert all(r['first3']>=0 and r['reclose_count']==0 for r in episodes)
        assert sum(r['interval']for r in episodes)==n['interval']
        assert sum(r['nz']for r in episodes)==n['nz']
        near(statistics.median(r['waiting_motion']for r in episodes),n['waiting_motion'])
        near(statistics.mean(r['model_yerr']for r in episodes),sim['depth'][sp]['model_yerr'])
        assert sum(int(abs(r['after_push'])<=12)for r in episodes)==n['scheduled_push']
    assert len(sim['responses'])==10 and sum(x['fully_observed']for x in sim['responses'])==7
    for x in sim['responses']:
        near(x['end']-x['time'],x['gap'])
        assert x['fully_observed']==(x['gap']>=17/30)
    for k,row in sim['groups'].items():
        for f0 in ['n','qualified','complete','complete_ok','stuck','closed_before','stuck_move']:
            assert row['all'][f0]==sum(row[str(j)][f0]for j in range(3))
    w=sim['groups']['lift']['all']
    assert [w[k]for k in ('n','qualified','complete','complete_ok','stuck','closed_before','stuck_move')]==[90,82,63,63,9,0,0]
    print('PASS: 50/8/8, 9481 training windows, 19 variants, Quiet 2100, 2228 matched inputs, 63 uncensored proxies')
if __name__=='__main__':main()
