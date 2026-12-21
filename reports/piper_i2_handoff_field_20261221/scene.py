"""Read the archived paired images by execution index for local inspection only."""
from pathlib import Path
import base64,json
def read(folder,ids):
    result={}
    for i,(key,ks) in enumerate(ids.items()):
        p,=folder.glob(key+'_*I2-*.jsonl')
        rows=[row for b in p.open('rb') if b'"sent"' in b and (row:=json.loads(b)).get('sent')]
        for k in ks:
            q=p.with_suffix('')/rows[k]['images']['scene']
            result[f'{i}_{k}']=base64.b64encode(q.read_bytes()).decode()
    return result
