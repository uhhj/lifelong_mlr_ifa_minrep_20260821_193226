"""Check the released aggregate outcomes, with no hardware access."""
import json,statistics as st
from pathlib import Path
base=Path(__file__).resolve().parent
rows=json.loads((base/'episodes.json').read_bytes())
a,b=rows[:7],rows[7:]
t=json.loads((base/'timing.json').read_bytes())
assert [len(a),len(b)]==[7,12]
assert [sum(r['n'] for r in group)for group in [a,b]]==[2868,5018]
assert [r['idx']for r in a if r['align']]==[5,6]
assert sum(r['reconcile']for r in a)==0
assert [r['idx']for r in a if r['bad_send']]==[1,7]
assert [r['idx']for r in a if r['end']>30 and r['budget']==60]==[3,5,6]
assert sum(r['rejected'] for r in a)==5
assert [st.median(r['Hz']for r in group) for group in (a,b)]==[14.39,25.98]
assert [st.median(r['age'][0]for r in group) for group in (a,b)]==[88.2,36.8]
assert all(r['transitions'][0][2]==55 for r in a)
assert all(len(r['transitions'])==1 for r in a[4:6])
assert all(r['tail_align']==r['tail_n'] for r in a[4:6])
assert [x[1]for x in a[2]['final']]==[1,1,0]
assert t['signals'][2]['reopen50']==41.774
assert t['episodes'][3]['camera']['wrist']==[[1420,1422,66.72]]
assert t['signals'][3]['last_window']==1
assert all(r['j5'][2:]==[0,0,0]for r in t['episodes'][:7])
print('PASS 7 Sync / 12 Quiet. Visual calls require the private recordings.')
