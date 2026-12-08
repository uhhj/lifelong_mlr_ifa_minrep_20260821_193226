"""Build a local, offline visual comparator. Publish only the code and metric JSON."""
import json
from pathlib import Path
from geometry import decode, measure

root = Path(__file__).resolve().parent
def load(k):
    return json.loads((root.parent/k).read_bytes())

starts = load('starts8.out')
trials = load('analysis8.out')
frames = load('pics8.out')
rows = []
for j, w, s in starts:
    rows.append((str(j), w, s))
for i, field in enumerate(trials['field']):
    assert frames[i][2][0] == 0
    rows.append(('field'+str(i+1),field['steps'][0][7],frames[i][4][0]))
data = {}
for k, w, s in rows:
    image = decode(s)
    front, wrist = [measure(image,view) for view in (0,1)]
    mid = (w[6]+w[7])/2
    data[k] = dict(overhead=front,wrist=wrist,wood_center=w[:2],jaw_edges=w[6:8],
                   jaw_center=mid,wood_relative=round(w[0]-mid,3))
    if k in ('51','field1','field2'):
        probes = [measure(image,1,x) for x in (22,25,27,29,31,33,36)]
        data[k]['sensitivity'] = {key:[min(p[key] for p in probes),max(p[key] for p in probes)]
                                  for key in ['right_at_y6','angle']}

assert len(data)==16
assert all(117<=data[str(j)]['wrist']['right_at_y6']<=157 for j, _, _ in starts)
assert all(data[k]['wrist']['right_at_y6']==93 for k in ('field1','field2'))
(root/'measurements.json').write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
tmpl=(root/'compare.template.html').read_text(encoding='utf-8-sig')
payload={k:dict(img=s,**data[k]) for k, _, s in rows}
page=tmpl.replace('%%DATA%%',json.dumps(payload,ensure_ascii=False))
assert '%%DATA%%' not in page and 'https:' not in page
(root/'I1-起姿画面对照.html').write_bytes(page.encode('utf-8'))
print(len(page),len(data))
