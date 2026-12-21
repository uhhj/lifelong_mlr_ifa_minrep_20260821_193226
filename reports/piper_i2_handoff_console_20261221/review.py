"""Recheck installation, all event runs and the fixed preview prefix without device access."""
from pathlib import Path
import ast, hashlib, json, struct

root = Path(__file__).resolve().parent
def load(name):
    return json.loads((root / (name+'.json')).read_bytes())
def sha(x):
    return hashlib.sha256(x).hexdigest()

def main():
    d = load('deployment')
    r = load('replay')
    c = load('checks')
    train = root.parent / 'piper_i2_handle_handoff_20261221'
    if train.is_dir():
        assert sha((train/'candidate.json').read_bytes()) == d['manifest']
        assert sha((train/'result.json').read_bytes()) == d['parent_settings']
        source = json.loads((train/'result.json').read_bytes())
        assert source['weights'] == r['handoff']['sha256']
        for field,row in zip(source['field'],r['windows']):
            assert row['changes'] == [[j,w]for j,t,w in field['new']]
            assert row['images'] == field['image_hash'] and row['n'] == field['n']
    assert d['parent_count'] == d['unchanged_entries'] == 48 and d['new_count'] == 49
    assert d['files'] == [205,207] and d['install']['unchanged'] == 203
    assert d['diff_fields'] == ['arm_adapter','handoff','version'] and d['runner_dispatch_only']
    assert d['duration'] == r['duration'] == 30 and d['config'] == [5,30,55]
    assert d['same_menu'] and d['verified_at_load'] and d['profile_idle']=='idle'
    assert 'cal1 + Move3' in d['selected']['version']
    assert d['profile'] == d['selected']['id'] == r['profile']
    assert d['registry'] == r['registry'] == d['install']['changed']['profiles.json']
    assert d['proof'] == d['install']['changed']['verified-'+d['profile']+'.json']
    assert d['source']['stage.py'] == d['stage']['source']
    assert d['source']['install.py'] == d['install']['source']
    assert d['source']['validate.py'] == r['source']
    for f,h in d['source'].items():
        assert Path(f).name == f and f.endswith('.py')
        data = (root/f).read_bytes()
        assert sha(data) == h
        ast.parse(data.decode('utf-8'))
    assert r['adapter'] == d['source']['handoff_predictor.py'] == d['install']['changed']['handoff_predictor.py']
    assert r['runner'] == d['install']['changed']['runner.py']
    assert r['handoff']['natural'] and r['handoff']['model']=='cal1+Move3'
    assert r['approach']['step']==1440 and r['pick4']['step']==900 and r['step']==1560
    assert r['head']=='A23-Retain' and r['jaw_epoch']==r['epoch']==15 and r['parent_jaw_epoch']==13
    assert r['reset_checks']==8 and r['pipeline']['frames']==8 and r['pipeline']['short_histories']==7
    assert r['transport']=='Pika USB 0x17' and r['dispatch_mm']==[55,5,55,30,55]
    assert all(abs(k-v)<0.021 for k,v in zip(r['dispatch_mm'],r['decoded_mm']))
    assert r['execution']=='mock' and r['phase']=='installed' and not r['hardware_commands']
    assert c['projection']['source']==d['source']['dispatch.py']
    assert c['diagnostic']['source']==d['source']['diagnostic.py']
    assert len(c['diagnostic']['tests'])==8 and not c['diagnostic']['hardware_commands']
    assert not c['projection']['hardware_commands'] and c['stage']['axes_targets_stages_exact']
    rr = r['windows']
    assert len(c['projection']['rows'])==len(rr)==4
    assert [u['n'] for u in rr]==[43,880,899,704]
    assert sum(u['n'] for u in rr)==r['n']==c['stage']['n']==2526
    assert [u['stage4'] for u in rr]==[0,263,0,248]
    assert sum(u['prefix'] for u in rr)==961
    for j,(row,q) in enumerate(zip(rr,c['projection']['rows'])):
        assert row['trial']==q['trial']==j+1
        assert row['max_error_rad']==q['max_error_rad']==row['goal_differences']==0
        assert all(q0 in [5,30,55]for q0 in q['goals'])
        assert row['changes']==[list(pair)for pair in zip([0]+q['indices'],q['goals'])]
        runs = [None]*row['n']
        for i,value in row['changes']:
            runs[i:]=[value]*(len(runs)-i)
        assert row['counts']==[runs.count(w)for w in [5,30,55]]
        assert row['targets']==q['target_hash']==sha(b''.join(struct.pack('<q',v)for v in runs))
        assert all(row[k]==c['stage'][k][j] for k in ('axes','targets','phases'))
        assert all(runs[i]==v for i,v in q['usb_events'])
        assert q['windows']==row['n'] and q['same_as_projection']
    assert rr[1]['modes'][1]==[274,'release'] and rr[1]['modes'][3]==[617,'transfer']
    assert rr[2]['modes'][1]==[431,'release'] and rr[3]['modes'][2]==[230,'transfer']
    assert d['can']['source']==d['source']['passive.py'] and d['can']['tx_delta']==0
    assert list(d['can']['status'])==['0001010000000000'] and len(d['can']['pairs'])==3
    for log in [d['read'],d['second_read']]:
        m=log['measurements']
        n=m['verified_eight']
        assert log['profile']==d['profile'] and log['script']==d['source']['readonly.py']
        assert n==log['full_predictions']==log['events']['prediction']==m['device_counter_windows']['both_consecutive']
        assert not log['execution_started'] and not log['hardware_commands'] and log['mode']=='preview'
        assert log['button']=='disabled' and '0001010000000000'in log['panel_status']
        assert log['selected'] and log['manual_preserved'] and log['usb_online']
        assert log['can_tx_delta']==0 and log['can_rx_delta']>0 and log['can_error_deltas']==[0,0]
        assert m['opcode']=='0x17' and m['goals']=={'55':n} and m['handoff']=={'base':n} and m['arm']=={'steady':n}
    t=c['timing']
    assert t['script']==d['source']['timing.py']
    assert t['n']==n==2815 and t['over150']==m['after_first_over_150ms']==2
    assert len(t['over100'])==m['after_first_over_100ms']==4
    assert all(abs(z['total_ms']-z['to_prediction_ms']-z['after_prediction_ms'])<.002 for z in t['over100'])
    assert t['ms_after_first']['to_prediction'][-1]<100
    print('PASS 49 entries | 2526 archived windows, zero differences | 2815 read-only windows | no hardware actions')

if __name__=='__main__':
    main()
