from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
for n,h in d['files'].items():
    data=(root/n).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(data).hexdigest()==h,n
    if n.endswith('.py'):compile(data,n,'exec')
g=d['gpu']
assert d['same_install'] and d['old_preserved'] and not d['other_changes']
assert d['selected']['verified'] and d['selected']['mode']=='idle'
assert d['selected']['key']==g['profile']==d['preview']['profile']
assert g['native_can_offline_verified'] and not g['hardware_commands']
assert d['timer_live']==dict(m4=23,m5=23)
assert len(g['windows'])==8 and sum(x['blocks']for x in g['windows'])==424
assert sum(x['n']for x in g['field'])==2006 and sum(x['blocks']for x in g['field'])==253
assert all(x['pred_error']<1e-5 and x['sent_error']<1e-5 for x in g['field'])
assert [r['dy']for r in g['field']]==[17.07,4.79,4.85,8.14]
assert [w for r in g['field']for w in r['events'] if w[1]=='refresh']==[[512,'refresh',55],[508,'refresh',55]]
for n,h in g['candidate'].items():assert d['installed'][n]==h
p=d['preview']
assert p['live_prediction'] and p['closed_as_preview'] and p['tx']==p['exec_events']==p['usb_position_writes']==0
assert p['transport']['opcode']=='0x17' and (p['binary']['close_mm'],p['binary']['open_mm'])==(5,55)
assert p['verified_windows']==p['full_predictions']==p['stages']['M5'] and p['missing_state_windows']==0
assert all(v>0 for v in p['camera_log_rows'].values())
print('Read-only inference verified',p['verified_windows'],'windows. Startup status',d['resample']['frames']['status'],d['startup_pose_check'])
