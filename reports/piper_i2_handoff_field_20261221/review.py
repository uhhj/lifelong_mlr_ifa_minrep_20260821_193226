"""Recompute consistency of the published event metrics. Standard library only, no private input."""
from pathlib import Path
import hashlib,statistics,json,math,re
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_bytes())
def same(a,b):
    assert math.isclose(a,b,rel_tol=0.,abs_tol=0.00001),(a,b)
def valid(d):return bool(re.fullmatch('[a-f0-9]{64}',d))
def diff(a,b,reported):
    for u,v,d in zip(a,b,reported):same(u-v,d)
p=read('field.json')
rows=p['episodes']
cmp=p['paired']
ref=read('reference.json')
vib=read('vibration.json')
meta=read('sources.json')
s=meta['station'];last=meta['final_read']
assert last['state'] and last['digest']==s['digest'] and s['same'] and s['n']==last['n']==2 and s['hash_count']==207
assert all(valid(v)for v in s['files'].values())
assert [q['main']for q in meta['sources']]==last['hashes']+last['prev']
for name,checksum in meta['code_sha256'].items():
    assert Path(name).name==name and valid(checksum)
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==checksum,name
assert len(rows)==len(vib)==len(meta['sources'])==5
assert len(cmp)==2 and sum(q['windows']for q in cmp)==1524
assert sum(q['axes_differ']for q in cmp)==48
assert sum(b['passive_pairs']for b in vib[:2])==10543
for k,(b,v,m)in enumerate(zip(rows,vib,meta['sources'])):
    assert b['start']==v['episode']==m['start'][11:19]
    assert b['n']==m['n'] and valid(m['main']) and valid(m['inputs'])
    t=b['handle_open_s']
    for pct,edge in b['arrival'].items():
        same(edge['cam']+edge['delay'],t or b['duration'])
    if t is not None:
        same(t-b['final_handle_close'],b['pull_before_open'])
        same(b['grasp_s']-t,b['hand_to_cube_s'])
        assert b['hand_response_1mm']<b['hand_response_50mm']
    if b['place_s']:
        same(b['reclose_s']-b['place_s'],b['open_span'])
        diff(b['reclose_xyz'],b['release_xyz'],b['release_to_close'])
        diff(b['release_xyz'],b['hand_xyz'],b['offset_from_handle'])
    if k>=2:continue
    c=cmp[k]
    assert b['n']==v['matches']==c['windows']==c['live_exact']==c['jaw_matches']
    assert v['passive_can_error_frames']==c['gap_in_window']==0
    assert valid(m['scene_sha']) and valid(c['rgb_window_sha'])
    assert c['axes_last']-c['axes_first']+1==c['axes_differ']
    assert b['n']-c['axes_last']-1==c['after_transfer_identical']
    assert c['natural_open'] and c['base_open_score']<0
    assert b['stop_acknowledged'] and b['duration']<30 and t<b['transfer_s']<b['grasp_s']<b['place_s']
    same(b['transfer_s']-t,b['transfer_delay'])
    assert b['transfer_width']>c['bridge_exit_observed_mm']>30
    assert b['hand_response_1mm']<b['transfer_delay']<b['hand_response_50mm']
    assert b['open_n']==b['positive_X_while_open'] and b['open_span']<1.40
    assert b['width_1'] is None and b['width_50'] is None and b['refresh_count']==0
    assert b['jaw_at_open'][2]==max(b['jaw_at_open']) and b['jaw_at_close'][0]==max(b['jaw_at_close'])
    assert b['reclose_goal']==30 and b['phase_reclose']==5
    assert b['ownership']=='settle_held' and b['sustain_weight_min']>.99
    assert b['motor_minmax_mm'][1]-b['motor_minmax_mm'][0]<.08
    assert abs(b['motor_ma'][1]-b['ma_500ms_before'])<5
    assert b['motor_ma'][2]<-900 and b['motor_n']>=85
    diff(b['end_xyz'],b['release_xyz'],b['after_release'])
    diff(b['end_xyz'],b['reclose_xyz'],b['after_reclose'])
    assert b['after_release'][0]>55 and b['after_reclose'][2]<-55
    assert b['release_xyz'][0]>ref['demo']['ranges']['x'][-1][0]
    assert b['arrival']['90']['delay']<rows[2]['arrival']['90']['delay']
    assert b['transfer_width']>rows[2]['transfer_width']
    assert v['pink_rim']['ptp_px']>4*vib[2]['pink_rim']['ptp_px']
    assert v['stages']['aroundClose']['passive_X'][0]==6
    assert v['stages']['aroundClose']['motion_mm']>vib[2]['stages']['aroundClose']['motion_mm']
    assert v['stages']['aroundClose']['displacement']['obs_to_send_sd']>2
    assert v['stages']['toCube']['motion_mm']>vib[2]['stages']['toCube']['motion_mm']
    assert all(abs(j-b['grasp_s'])>1 for j in v['gaps_over_60ms'])
hist=ref['history']
assert len(hist)==len(set(z['source']for z in hist))==10
assert sum(z['policy']=='M7'for z in hist)==5
assert sum(z['repeat']for z in hist)==3
assert sum(b['open_n']for b in rows[:2])==40
times=[z['to50'] for z in hist]
same(statistics.median(times),1.010065)
same(min(times),.76203)
same(max(times),2.48663)
same(next(z['to50']for z in hist if z['source']==meta['sources'][-1]['main']),rows[-1]['width_50'])
assert rows[-1]['width_50']<rows[-1]['open_span'] and rows[-1]['width_at_reclose']>54
assert ref['demo']['rows']==50 and ref['demo']['lower_gap_count']==1
assert rows[2]['place_s'] is None and rows[3]['handle_open_s'] is None
assert rows[0]['hand_to_cube_s']>rows[2]['hand_to_cube_s']>rows[1]['hand_to_cube_s']
print('PASS 2 executions, 1524 paired forecasts, 48 bridge-only changes, 10543 CAN observations, 40/40 positive X, 50 training references, 10 load events')
