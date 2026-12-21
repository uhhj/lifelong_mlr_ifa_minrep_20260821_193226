"""Recheck published summaries without the PiPER environment. Python standard library only."""
from pathlib import Path
import json,math,hashlib,ast
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/(n+'.json')).read_bytes())
def by_id(rows):return {row['i']:row for row in rows}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    assert __debug__
    for f in D.glob('*.py'):ast.parse(f.read_bytes())
    b=read('field')
    v=read('directions')
    w=read('aperture')
    z=read('projection')
    old,new=[by_id(read(k)['replay'])for k in ['direct','installed']]
    rows=by_id(b['records'])
    assert list(rows)==list(range(1,7))
    trial=list(rows.values())[:5]
    assert [x['n']for x in trial]==[598,843,658,395,876]
    assert sum(x['n']for x in trial)==sum(x['continuous_windows']for x in trial)==3370
    assert sum(x['extra_predictions']for x in trial)==2 and all(x['stop_ack']for x in trial)
    assert sum(x['reason']=='现场结束执行'for x in trial)==4
    assert [x['cube_close']for x in trial]==[None,None,455,None,None]
    assert [j for x in trial for j,g in x['writes']if g==30]==[455]
    assert len({x['profile']for x in trial})==1 and 'SettleHeld' in trial[0]['profile']
    assert rows[6]['n']==704 and 'M7' in rows[6]['profile']
    for i,f in rows.items():
        a=old[i];n=new[i]
        assert f['sha256']==a['source']==n['source'] and a['rgb']==n['rgb'] and len(n['rgb'])==64
        assert a['windows']==n['windows']==f['n']
        if i==6:continue
        assert n['different_goals']==0 and set(n['identical_to_installed'].values())=={0}
        assert [[j,g]for j,_,g in f['widths']]==n['changes']
        assert a['max_vs_pure_sustain_mm']==0 and n['max_post_difference_mm']==0
        assert abs(a['max_post_difference_mm']-f['max_settle_difference_mm'])<1e-9
        assert sum(f['predicted_close_hold_open'])==(f['cube_close']+1 if f['cube_close']else f['n'])-f['handle_release']-1
        assert f['closest_to_close_index']<f['n']
        assert abs(f['best_margin']-(f['closest_scores'][0]-max(f['closest_scores'][1:])))<.0002
        assert f['initial_detected']==8
    ids=[1,3,5]
    assert sum(rows[i]['qualifying']for i in ids)==1077
    assert all(old[i]['same_goal_after_release']==old[i]['post_n']==rows[i]['qualifying']for i in ids)
    assert max(old[i]['max_post_difference_mm']for i in ids)<.028
    assert [old[i]['different_goals']for i in [4,5]]==[30,163]
    assert [rows[i]['predicted_close_hold_open']for i in ids]==[[0,299,0],[1,182,0],[0,393,0]]
    assert rows[3]['end_held_goals']==rows[3]['end_held_stage_windows']==rows[3]['after_close_count']==202
    assert v['votes'][1]['later_winners']==[0,202,0] and v['votes'][1]['window']==455
    assert rows[3]['post_close_s']>6.7 and rows[3]['height_change_after_1p5']==-4.3
    assert rows[6]['height_change_after_1p5']>107 and rows[6]['current_abs_median']==1044
    assert rows[3]['current_abs_median']==69 and rows[3]['width_half_to_1p5'][1]==29.99
    assert not rows[4]['trace']['history_exists']and rows[4]['trace']['widths'][-1]==.6536
    assert '超出绝对范围'in rows[4]['reason']
    assert b['demos']['counts']==[50]*3 and b['demos']['count_low_before_close']==50
    assert b['demos']['grip_center_test']['12']['n']==50
    assert rows[3]['close']['center']==[64.92,99.98]and rows[6]['close']['center']==[101.99,127.15]
    assert all(x[0]<66 for x in rows[3]['sensitivity'])
    u=by_id(v['direction']['trials'])
    assert v['direction']['demo']['improved']==47
    assert [u[i]['low_index']for i in ids]==[431,399,610]
    totals=[]
    for period,label in [('before_low','before_low'),('low','low_first_20')]:
        group=[u[i][period]for i in ids]
        for i,y in zip(ids,group):
            score=new[i]['steps'][label]['model']
            assert y['n']==y['top_visible']==score['n']
            assert score['toward']==y['pred'][0]==y['sent'][0]==y['dynamic'][0]
            assert y['down_count']==score['down']
        totals.append([sum(y['n']for y in group),sum(y['pred'][0]for y in group),sum(y['down_count']for y in group)])
    assert totals==[[115,22,114],[60,59,60]]
    assert w['median_mm']==62.4 and [q['real']['toward']for q in w['rows']]==[12,6,4,15]
    assert all(q['real']['toward']==q['median']['toward']for q in w['rows'])
    assert max(q['shift_mm'][2]for q in w['rows'][:3])<=.0801
    assert z['span']==[280,347]and z['n']==z['projected_n']==67
    a=z['rows']['obs_close']
    assert [a[k][0]for k in z['order']]==[51,43,15,16]
    assert z['m7_higher_sent']==z['confirmed_focus_n']==81
    assert new[6]['actual_close_point']['model']['toward']==15 and new[6]['changes'][3]==[365,30]
    assert new[6]['actual_close_point']['recorded']['toward']==51
    assert new[6]['actual_close_point']['E15']['toward']==15 and new[6]['actual_close_point']['steady']['toward']==17
    ref=D.parent/'piper_i2_settle_console_20261221'/'evidence.json'
    if ref.exists():
        prior=json.loads(ref.read_bytes())
        assert prior['id']==trial[0]['profile']
        for path in ['profiles.json','runner.py','settle_predictor.py']:
            assert prior['changes']['changed'][path]==b['station'][path]
    print('PASS 5 executed trials, 3370 exact recorded windows, M7 reference 704 windows, 50 train demos')
    print('PASS 22/115 then 59/60 toward estimated target. Downward 114/115 then 60/60.')
    print('PASS 1077 same post-release jaw targets, 1 empty close, 202 following hold predictions')
    print('PASS M7 vs installed toward observed closing point: raw 51 vs 15, projected 43 vs 16 of 67')
if __name__=='__main__':verify()
