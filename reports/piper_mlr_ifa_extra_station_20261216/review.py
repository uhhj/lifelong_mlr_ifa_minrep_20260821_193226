"""Verify selectors, archive parity, preview receipts and reviewed source digests."""
from pathlib import Path
import hashlib, json, ast
here=Path(__file__).resolve().parent
audit=json.loads((here/'evidence.json').read_bytes())
v=audit['verify']
for f,h in v['source_hashes'].items():
    src=(here/f).read_bytes().replace(b'\r\n',b'\n')
    ast.parse(src)
    assert hashlib.sha256(src).hexdigest()==h,f
for k in ('e10_evidence_unchanged','preserved_controls','unchanged_legacy_modules','installed_verified','backup_verified'):
    assert v[k]
assert audit['install']['deployed_profiles']==30
assert v['unchanged_originals']==audit['install']['prior_profiles']==26
assert len(audit['install']['installed'])==6
assert v['selected_at_launch']=='B1-MLR-IFA-E31-20261216'
sel={x['profile']:x for x in audit['selector']}
val=audit['validation']['tasks']
field=audit['field']
assert len(sel)==7 and len(val)==len(field)==4
assert sum(x['inputs'] for x in val.values())==audit['validation']['total']==5806
assert sum(x['same'] for x in field.values())==2799
assert sum(x['component_differences'] for x in val.values())==3
for t,epochs,pair in [('B1',[10,31],(30,70)),('I1',[10,31],(30,70)),('B3',[10,7,4],(5,55))]:
    for e in epochs:
        k=f'{t}-MLR-IFA-E{e}-20261216'
        a,b=pair
        assert f'E{e} ' in sel[k]['details'] and '0x17' in sel[k]['details']
        assert f'{a} mm 收爪 / {b} mm 张开' in sel[k]['details']
        if e==10:
            continue
        x,y=val[k],field[k]
        assert x['sha256']==y['sha256'] and x['sha256'][:12] in sel[k]['details']
        assert x['unit_test_mm']==[a,b,b] and x['binary_differences']==y['binary_differences']==0
        assert y['windows']==y['same'] and y['max_abs']==0
        assert x['inputs']==dict(B1=1542,I1=1436,B3=1414)[t]
        assert x['episodes']==8 and len(x['windows'])==3
failed=audit['failed_starts']
assert len(failed)==7 and sum('native-roi74' in r['profile'] for r in failed)==6
assert all(r['error']=='USB serial EBUSY (16)' and r['preview_image'] and not r['main_log'] for r in failed)
p=audit['previews']
assert len(p)==7
assert all(not x['active'] and x['end']=='preview' and x['paired_preview'] and x['rx_delta']>0
           and x['tx_delta']==x['write_flags']==0 and x['commands']==['beat','close'] for x in p)
assert p[2]['detail']=='SDK 接收队列丢帧' and p[2]['profile']==p[-1]['profile']
assert all(x.get('feedback_dim')==7 for x in p if x!=p[2])
assert [x['archive_preview_steps'] for x in p]==[0,0,0,0,9,11,0]
assert all(not x['ready'] for x in p[4:6])
print('Verified four added and three retained selectors, 5806 validation and 2799 field windows, seven previews.')
