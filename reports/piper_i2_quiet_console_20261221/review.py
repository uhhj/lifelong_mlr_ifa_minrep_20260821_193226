from pathlib import Path
import hashlib,json,ast
D=Path(__file__).resolve().parent
def read(f):
    return json.loads((D/(f+'.json')).read_bytes())
def verify():
    assert __debug__
    p=read('deployment')
    a=read('evidence')
    for k,v in p['code'].items():
        raw=(D/k).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(raw).hexdigest()==v
        ast.parse(raw)
    assert p['code']['quiet_predictor.py']==p['installation']['changed']['quiet_predictor.py']
    assert p['installation']['count']==50 and p['installation']['old_count']==49
    assert p['installation']['unchanged']==205
    assert p['entry']==a['profile']==p['selected'] and p['settings']==[5,30,55,30,'pika_usb17']
    assert a['hardware_commands']==0 and a['n']==2228 and a['reset_checks']==6
    assert a['adapter']==p['code']['quiet_predictor.py'] and a['source']==p['code']['validate.py']
    assert a['runner']==p['installation']['changed']['runner.py']
    assert a['quiet']['step']==2100 and a['quiet']['sha256']=='5764eddf9f44f3e860c0250a82a3c4c4466000f52c4f4aa4bf8c506ca7a8ab45'
    assert a['dispatch_mm']==[55,5,55,30,55] and a['duration']==30
    assert len(a['windows'])==len(a['mock'])==3
    for w,d,n in zip(a['windows'],a['mock'],[714,810,704]):
        assert w['n']==d['windows']==n and w['stage5']>0
        assert w['targets']==d['target_hash'] and d['same_as_projection']
        assert max(w['max_error_rad'],w['native'])<1.e-6
        assert w['changes']==[list(v)for v in zip([0]+d['indices'],d['goals'])]
    live,passive=read('preview')
    assert live['selected'] and live['manual_preserved'] and live['mode']=='preview'
    assert live['profile']==p['entry'] and live['script']==p['code']['readonly.py']
    assert live['usb_online'] and live['measurements']['opcode']=='0x17'
    assert live['full_predictions']==live['measurements']['verified_eight']==live['measurements']['device_counter_windows']['both_consecutive']==217
    assert live['hardware_commands']==live['can_tx_delta']==passive['tx_delta']==0
    assert not live['execution_started'] and live['button']=='disabled'
    assert passive['source']==p['code']['passive.py'] and passive['status']=={'0001010001000000':301}
    print('PASS 50 entries, 2228 fixed inputs, Quiet 2100 with mock dispatch')
if __name__=='__main__':verify()
