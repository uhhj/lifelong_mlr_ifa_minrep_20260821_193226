"""Combine the local private observation viewer and local numeric plots. Do not publish their contents."""
from pathlib import Path
import json,sys
def render(source,series,out,template):
    payload=source.read_text('utf-8')
    old=json.loads(payload.split('const data=',1)[1].split(';\nconst info=',1)[0])
    new=json.loads(series.read_bytes())
    assert len(new)==len(old)==6
    for i,(a,b)in enumerate(zip(old,new)):
        assert len(a['samples'])==len(b['rows'])
        assert b['episode']==i+1 and b['selected']=='jointview_0900'
        for r,s in zip(a['samples'],b['rows']):
            assert len(s)==15 and round(r[0]*1000)==s[0]and r[2]==s[13]
        b['frames']=[e[:2]for e in a['frames']]
        b['start']=a['start']
    new[-1]['ref']=next(x[2]for x in old[-1]['frames']if x[0]==360)
    assert sum(len(q['rows'])for q in new)==4074
    assert sum(len(q['frames'])for q in new)==75
    html=template.read_text(encoding='utf-8').replace('__PRIVATE_ARRAY__',json.dumps(new,separators=(',',':')))
    assert '__PRIVATE_ARRAY__'not in html and '.fetch('not in html
    out.write_text(html,encoding='utf-8',newline='\n')
    print('Private viewer',out.name,out.stat().st_size)
if __name__=='__main__':render(*map(Path,sys.argv[1:5]))
