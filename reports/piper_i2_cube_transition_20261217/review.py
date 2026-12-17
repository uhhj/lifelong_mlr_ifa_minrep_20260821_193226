"""Verify only the reviewed summary and script digests, without a robot or model."""
from pathlib import Path
import hashlib,json,ast
root=Path(__file__).resolve().parent
d=json.loads((root/'evidence.json').read_bytes())
assert len(d['files'])==10 and len(d['console_unchanged'])==8
for name,sha in d['files'].items():
    assert Path(name).name==name and name.endswith('.py')
    src=(root/name).read_bytes()
    ast.parse(src)
    assert hashlib.sha256(src).hexdigest()==sha
assert d['training']['real']==20202 and d['training']['train_episodes']==50
assert d['training']['total']==53604
sel=d['selected']
assert min(sel['validation'],key=lambda n:sel['validation'][n]['cost'])==sel['name']=='m3'
tr=d['field']['trials']
for k,n,old,cl in [('2',405,2,[378,375]),('4',393,3,[383,382]),('3',263,3,None)]:
    row=tr[k]
    assert row['n']==n
    for j,name in enumerate(['old','candidate']):
        item=row[name]
        assert item['faults']==[] and item['n_checked']==n-1
        assert item['bounces']==(0 if j else old)
        u=d['continuous'][k][name]
        assert u['fault'] is None and u['n']==n-1
        if not j:assert u['max_change_rad']<1.e-6
        if cl:
            assert item['close']==cl[j] and item['within18']==0
            assert len(item['targets'])==7
    if cl:
        delta=sum(c[2][1]-b[2][1]for c,b in zip(row['candidate']['targets'],row['old']['targets']))/7
        assert abs(delta-row['change'][1][1])<.02
assert tr['2']['candidate']['last_intent']==0 and tr['4']['candidate']['last_intent']==1
assert d['field']['analysis_horizon_s']==23
assert d['test']['old']['n']==d['test']['candidate']['n']==411
assert d['test']['candidate']['cube'][1]<d['test']['old']['cube'][1]
assert d['test']['candidate']['opening'][1]>d['test']['old']['opening'][1]
for row in d['test'].values():
    hits=[abs(e[1])for e in row['events']if e[1] is not None]
    assert len(hits)==6 and round(sum(hits)/len(hits),3)==row['timing'][1][1]
iv=d['intervene']['width']
assert len(iv)==8 and all(e['original'][0]==8 for e in iv)
assert sum(e['intervention'][0]==0 for e in iv)==5
assert sum(e['intervention'][0] for e in iv)==9
usb=d['usb_audit']['results']
assert sum(x['count']for x in usb)==3982
assert [x['anomalies']for x in usb]==[[],[],[993],[]]
assert usb[2]['inferred_width'] is None and usb[2]['original_range_fault']
print('Verified I2 replay, both field trials, auxiliary USB audit, test and script digests')
