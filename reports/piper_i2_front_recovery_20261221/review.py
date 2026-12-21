"""Recompute reported counts from the reviewed public evidence without any robot or model."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parent
def get(name):return json.loads((D/name).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):return math.isclose(a,b,abs_tol=1.e-7)
files=get('sources.json')
for name,h in files.items():assert Path(name).name==name and sha(D/name)==h,name
v=get('verification.json');u=v['status']
a=get('episodes.json');b=get('bundle.json')
assert b['private_bundle']==u['package']==hashlib.sha256(json.dumps(b['files'],sort_keys=True).encode()).hexdigest()
for name,h in b['files'].items():
    if name.endswith('.py'):assert files[name]==h
assert len(b['core'])==u['original_hashes']==13
assert b['settings']==[5,30,55,30,'pika_usb17']
assert u['app_files']==209 and u['hardware_commands']==u['policy_station_changes']==0
assert len(a)==12==len(v['sources'])
g=get('grasp.json');t=get('response.json');h=get('heldout.json')
models=get('index.json')['variants']
assert sum(q['n']for q in a.values())==5018==u['windows']
for f,s in zip(v['check']['cases'],v['sources']):
    assert f['n']==s['n'] and f['i']==s['i']and s['max_diff']==0
    k=str(s['i']);c=a[k];m=models[k]['sync']
    assert s['n']==c['n']==c['all_native_steps']
    assert m['arm']==s['current']and m['latent_transfers_without_grasp']==0
    assert f['step_deg']<=1.200001 and f['max_q_gap']<1.e-6
    for run in models[k].values():assert run['n']==s['n']
    for name in ['events_before','events_after']:
        seq=c[name];assert all(e[1]in(5,30,55)for e in seq)
        assert all(y[0]>x[0]and x[2]<y[2]for x,y in zip(seq,seq[1:]))
    assert c['grip5']==[sum(mm==5 for j,mm,tm in c[name])for name in ['events_before','events_after']]
    if 'held'not in c:
        assert c['grip5'][1]==0 and c['entry'][1]is None
    else:assert c['entry'][0]==c['entry'][1]
def counts(ids,key):
    f=[a[i]['motion'][key]for i in ids]
    return [sum(x[t][0]for x in f)for t in ['original','native']]+[sum(x['n']for x in f)]
assert counts('69','last')==[51,0,54]
assert counts('69','high')==[110,0,113]
assert counts(['8','11','12'],'last')==[55,0,80]
assert sum(a[i]['grip5'][0] for i in '2578')==11
assert sum(models[i]['sync']['switches']for i in a)==10
assert sum(models[i]['sync']['reconciled']for i in a)==312
assert a['8']['entry']==[234,None]
assert len(u['repaired'])==5 and sum(f['changed_observations']for f in v['check']['cases'])==1
assert [e[0] for e in u['repaired']]==list(range(625,630))
assert {e[1][0][1]for e in u['repaired']}=={11988642}
assert 625 in [j for j,z,q in a['1']['events_before']if z==5]
assert 625 not in [j for j,z,q in a['1']['events_after']if z==5]
cases=g['panel']['cases']
assert [sum(cases[i][k]['projected']['positive']for i in '257')for k in ['original','sync']]==[37,79]
assert sum(cases[i]['n']for i in '257')==83
s=g['stages']
assert [sum(s[k]['cross']['per_contact'])for k in ['paired','side']]==[28,32]
assert all(z['alignment']==z['n']and not z['pick']for z in s['kept_history'])
eq=pre=blocked=0
for k in ['1','3','4','10']:
    e=a[k];q=e['held']
    orig=e['events_before'];new=e['events_after']
    assert [(p[0],p[1])for p in orig if q['first_at_cube']<=p[0]<=q['clear']]==[(p[0],p[1])for p in new if q['first_at_cube']<=p[0]<=q['clear']]
    assert q['open']<=q['clear']<=q['withdraw'][1]and q['clear_to_request_ms']>0
    assert q['unchanged_send']<1.e-6 and q['equal_clean']==e['n']-q['transfer']
    assert close(q['seconds'][0]-q['seconds'][1],q['lead'])
    z=t['handle'][k]
    assert close(z['fixed']['budget'],q['remaining'])
    assert close(z['same']['budget'],q['remaining']+z['same']['lead'])
    assert z['stuck']['transfer']is None
    x=t['tail'][k]['block'];assert x['up_n']==0 and x['close']is None
    eq+=q['equal_clean'];pre+=q['equal_observed'];blocked+=x['n']
assert (eq,pre,blocked)==(1560,1491,228)
assert round(t['handle']['1']['same']['budget'],2)==4.12
assert t['reference']['1']['suffix']['2']is None
assert [round(t['reference'][k]['suffix']['2']['from_request'],2)for k in ['3','4','10']]==[3.55,2.95,2.81]
assert [k['episodes']for k in h['sets']]==[50,8,8]
for name in ['val','test']:
    f=h[name];assert f['first_close_kept']==8
    for gain in ['0.0','1.5']:
        b=f['release'][gain]
        assert b['n']==8 and close(sum(abs(x['row'])for x in b['events'])/8.,b['mae'])
        assert close(max(x['remaining']for x in b['events']),b['remaining_max'])
print('PASS 12 runs / 5018 windows / 4 variants / 1560 clean suffix windows / 1491 raw-identical')
print('PASS projected downward 51->0 of 54, high current overlap 110->0 of 113, panel direction 37->79 of 83')
print('PASS 11 proposals, false pickup, 4 releases, 228 loaded-width probes, 50/8/8 split and artifact digests')
