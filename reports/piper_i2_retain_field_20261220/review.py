"""Verify consistency of published aggregate evidence without any sensors, archives or GPU."""
from pathlib import Path
from statistics import median
import json,hashlib,re

root=Path(__file__).resolve().parent
def load(n):return json.loads((root/(n+'.json')).read_bytes())
def sha(v):return re.fullmatch('[a-f0-9]{64}',v)
def total(runs,side):
    pairs=[u['side_correction'][side] for u in runs]
    return [sum(v) for v in zip(*pairs)]
def aggregate(rows):return [sum(v)for v in zip(*(u['outward_over2'] for u in rows))]
def check():
    info=load('evidence')
    r=load('outcomes')
    v=load('vision')
    p=load('paired')
    b=load('bus')
    s=load('response')
    h=load('timing')
    assert info['checked'] and info['unchanged_files']==201
    assert all(sha(x)for x in info['code'].values())
    assert info['fk']==info['code']['i1_eef_ik.py']
    k=root.parent/'piper_i1_train50_d35_station_20261208'/'i1_eef_ik.py'
    if k.exists():assert hashlib.sha256(k.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==info['fk']
    assert len(set(u['source']for u in r))==len(r)==12
    assert all(sha(u['source']) and sha(u['inputs'])for u in r)
    assert [u['run']for u in r]==list(range(1,13))
    assert info['recent'][0][-1]==0 and not info['recent'][0][2]
    assert all(u[1] for u in info['recent'])
    assert [u[0]for u in info['recent'][1:]]==[a['stamp']for a in r[:4]]
    assert [u[3]for u in info['recent'][1:]]==[a['n']for a in r[:4]]==[455,210,320,269]
    assert sum(u['n']for u in r[:4])==p['reproduced']==info['verified']==1254
    assert len(b['active'])==len(b['pretrial'])==4
    assert all(sha(x)for x in b['hashes'].values())
    assert [a['delta_j1_deg']for a in b['pretrial']]==[0,7.936,-7.907,3.27]
    bad=[u for u in b['events']if u['arm']=='0x5']
    assert len(bad)==4 and all(-48<x['start_offset_s']< -41 and 80<=x['duration_ms']<86 for x in bad)
    ref=info['reference']
    assert [ref[k]['n']for k in ('train','val','test')]==[50,8,8]
    assert all(sha(x)for x in ref['hashes'].values())
    assert ref['train']['gaps']==0 and ref['train']['near']==7 and ref['train']['advance_y'][3]==4.9411
    assert v['mid']==median(v['samples'])==354.5
    assert len(v['cases'])==len(r)==len(h['attempts']) and sum(u['checked']for u in v['cases'])==286
    for i,u in enumerate(v['cases']):
        assert sha(u['scene_digest']) and u['rod']-v['mid']==u['delta']
        assert abs(median(j[1]for j in (u['registered'][1:]or u['registered']))-u['relative'])<.006
        a=r[i]
        assert u['at']==a['first_or_last'][0] and u['index']==i
        if a['closing']:
            assert abs(a['early_300_peak']-a['first_or_last'][1]-a['early_300_advance'])<.002
            assert abs(a['at16'][1]-h['attempts'][i]['matched_y'][2])<.002
        if a['hold']:
            assert a['hold']['last']-a['hold']['first']+1==a['hold']['count']
        if i>=4:continue
        assert a['stop_ack'] and a['reduce']==a['camera_zero']==a['at_send_zero']==0
        assert a['to16_ms']<a['to6_ms'] and 430<=a['to16_ms']<=498
        assert a['changes'][1][1]==a['changes'][-1][1]==5 and a['changes'][0][1]==55
        assert a['changes'][1][0]==a['first_or_last'][0]
        assert all(z['nonconsecutive']==0 and z['meta']=={'ok':z['n']} and z['n']==z['unique'] and sha(z['sha'])for z in a['cameras'])
        assert not b['active'][i]['errors'] and set(b['active'][i]['errcode'])=={'0000'}
        x=h['attempts'][i]['correction_after6']
        assert x['n']==a['n']-a['earliest_under6'][0]==a['samples_after_under6']
        assert not x['not_closed'] and not a['after_under6_outward_over2'] and x['max_raw_out']<.1
        q=p['same_input'][i]
        assert q['new']['frame']==a['first_or_last'][0]
        assert q['new']['frame']-q['previous']['frame']==q['windows']
        assert abs(q['new']['xyz'][1]-q['previous']['xyz'][1]-q['gain_y'])<.002
    assert total(r[:4],'plus')==[10,36] and total(r[:4],'minus')==[31,32]
    assert total(r[6:11],'plus')==[0,23] and total(r[6:11],'minus')==[54,55]
    assert [c['delta']for c in v['cases'][:6]]==[-4,-56,-8.5,-30,-96,-150]
    assert [x['windows']for x in p['same_input']]==[27,0,2,12]
    assert not r[5]['closing'] and [bool(u['hold'])for u in r[:4]]==[False,False,True,False]
    assert sum(a['samples_after_under6']for a in r[:4])==649
    assert all(r[i]['hold']for i in range(6,12))
    assert r[2]['hold']['span']==.1968 and r[11]['hold']['span']==2.30013
    assert h['levels']==[25,20,16,14]
    assert all(196.8<y<200 for u in h['attempts'][:4] for y in u['matched_y'])
    assert all(207.9<y<219.6 for u in h['attempts'][6:11] for y in u['matched_y'])
    assert all(y>220.6 for y in h['attempts'][11]['matched_y'])
    for k in ('2','3'):
        values=[h['attempts'][i]['predicted_pull'][k]['send_ms']for i in (2,11)]
        assert abs(values[0]-values[1])<3
    assert s['order']==['recorded','state_only','geometry_only','both']
    late=[u for u in s['measurements']if u['subset']=='stalled']
    loaded={u['trial']:u for u in s['measurements']if u['subset']=='loaded'}
    assert aggregate(late)==[0,0,14,44] and sum(x['n']for x in late)==44
    assert loaded[12]['outward_over2']==[66,0,0,0] and loaded[12]['n']==70
    assert all(r[k-1]['hold']['count']==v['n']for k,v in loaded.items())
    assert p['same_input'][2]['near_load']['sustain']==loaded[3]['mean'][0]
    assert [u['target']for u in info['third']]==[5]*4 and info['field_note']['trial']==3
    print('PASS | 4 field, 8 references, 1254 reproduced, 286 frame pairs, 649 post-loss, 44 probes, 70 M7')
    print('Y<16mm aperture medians (new/Steady/M7):',*[round(median(a['at16'][1]for a in group),3)for group in (r[:4],r[6:11],r[11:])])
if __name__=='__main__':check()
