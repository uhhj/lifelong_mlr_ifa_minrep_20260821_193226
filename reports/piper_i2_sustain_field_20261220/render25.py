"""Generate a private, offline HTML comparison. No external assets or services."""
from pathlib import Path
import argparse,base64,json,sys
from aggregate25 import T,load
import numpy as np
def export(source,archive,template,target):
    data=load(source)
    selected=[[0,0],[0,34],[0,50],[0,65],[0,79],[0,103],[0,106],[0,108],[0,110],[0,115],[0,118],[0,120],[0,126],[0,130],[0,135],[0,175],[0,200],[1,0],[1,38],[1,58],[1,72],[1,106],[1,108],[1,120],[1,127],[7,0],[7,33],[7,42],[7,56],[7,72],[7,86],[7,106],[7,126],[7,127],[7,140],[7,147],[2,0],[2,30],[2,45],[2,54],[2,68],[2,80],[2,120],[2,140]]
    table={}
    for i in (0,1,7,2):
        t=T(data[i])
        rows={}
        for rank,j in selected:
            if i!=rank:continue
            frame=archive/f'snap25_{i}_{j}.jpg'
            rows[str(j)]=dict(y=round(t.x[j,1],1),z=round(t.x[j,2],1),
                width=round(t.q[j,6],1),target=int(t.u[j,6]),elapsed=round(t.cam[j]*.001,3),
                image='data:image/jpeg;base64,'+base64.b64encode(frame.read_bytes()).decode('ascii'))
        k=max(map(int,rows))+1
        table[str(i)]=dict(rows=rows,
            curve=np.c_[t.cam[:k]/1000,t.x[:k,1],t.x[:k,2],t.q[:k,6]].round(3).tolist())
    tpl=template.read_text(encoding='utf-8')
    html=tpl.replace('/*PAIRS*/null',json.dumps(table,allow_nan=False,separators=(',',':')))
    assert '/*PAIRS*/' not in html and html.count('data:image/jpeg;base64,')==len(selected)
    target.write_text(html,encoding='utf-8')
if __name__=='__main__':export(*map(Path,sys.argv[1:5]))
