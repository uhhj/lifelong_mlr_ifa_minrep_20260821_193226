"""Independent read-only verification of the primary values from raw dot products.

Does not import recompute.py. Cosines are reconstructed with 40-digit decimal
arithmetic from the decimal form of the archived FP64 inner products.
"""
from pathlib import Path
from decimal import Decimal as D, getcontext
import csv, hashlib, json, math

ROOT=Path(__file__).resolve().parent
getcontext().prec=40


def avg(x):
    values=list(x)
    return sum(values,D(0))/len(values)


def check(a,b):
    assert abs(D(a)-D(b))<D('1e-8'),(a,b)


def read(n):
    with (ROOT/n).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def direct(values):
    cs=[]
    neg=0
    for v in values:
        dot=v[5]+v[8]
        norm1=(v[3]+v[6]).sqrt()
        norm2=(v[4]+v[7]).sqrt()
        c=dot/norm1/norm2
        assert norm1>0 and norm2>0 and -1<=c<=1
        assert (dot<0)==(c<0)
        neg+=int(dot<0)
        cs.append(c)
    return avg(cs),D(neg)*100/len(cs),neg


def main():
    assert __debug__
    raw=(ROOT/'measurements.jsonl').read_bytes().replace(b'\r\n',b'\n')
    log=json.loads((ROOT/'runs.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==log['selected_sha256']
    data=[json.loads(line,parse_float=D) for line in raw.splitlines()]
    nvals=0
    m={}
    for z in data:
        a,j=z['id'].split('_')
        k=a,j,str(z['transition']),z['sel']
        assert j in ('42','43') or (a,j,z['transition'])==('GOAL','41',7)
        assert k not in m
        c,rate,neg=direct(z['values'])
        fixed=avg(direct(y['values'])[1]for y in z['fixed'])
        nvals+=len(z['values'])
        f=z['whole']
        de,hd=f['decoder'],f['head']
        fc=(de[3]+hd[3])/((de[1]**2+hd[1]**2)*(de[2]**2+hd[2]**2)).sqrt()
        check(fc,f['all'][0])
        m[k]=dict(n=len(z['values']),neg=neg,conflict=rate,mean_cos=c,full_cos=fc,fixed=fixed)
    assert len(m)==39
    for r in read('cells.csv'):
        key=tuple(r[v]for v in ('suite','seed','task','sel'))
        for field in ('n','neg','conflict','mean_cos','full_cos'):
            check(m[key][field],r[field])
    for r in read('summary.csv'):
        a,s=r['suite'],r['sel']
        xs=[m[a,j,t,s]for j in ('42','43')for t in ('7','8','9')]
        for field in ('n','neg'):
            check(sum(k[field]for k in xs),r[field])
        for field in ('mean_cos','conflict','full_cos'):
            check(avg(k[field]for k in xs),r[field])
        alt=next(t for t in read('controls.csv') if t['suite']==a and t['sel']==s and t['panel']=='fixed')
        check(avg(k['fixed']for k in xs),alt['conflict'])
    print('Independent decimal check passed:',len(m),'cells,',nvals,'pairs.')


if __name__=='__main__':
    main()
