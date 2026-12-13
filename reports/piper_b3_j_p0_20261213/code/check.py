"""Recheck source hashes, data ownership, gaps, relative labels, and all 50 original plans."""
import numpy as np, sys, json, hashlib
from pathlib import Path
import train5 as tr
from train5 import T, read, ROOT, OLD
from runner import verify as verify_sources

D=Path(__file__).resolve().parent
J=ROOT/'variants/J'
if __name__=="__main__":
    check=verify_sources()
    assert check["phase_source"]==read(ROOT/"data_checked.json")["phase_source"]
    ref=read(J/'preflight.json')
    assert T.file_hash(J/'weights/ema_035.pt')=='7c8258dd8f6d30ba0e6993682dc7ff88f4a05ad26840c29ca295ece879116eb7'
    assert ref["protocol"]["trainer"]==T.file_hash(ROOT/'code/train5.py')
    ds=tr.Dataset('J')
    tr.preflight(ds,D/'indices')
    data=read(D/'indices/preflight.json')
    assert data==ref
    assert ds.markers==read(J/'phase_marks.json')
    assert np.array_equal(ds.inputs[ds.starts["train"],:6],np.zeros((9179,6)))
    ns=[]
    for ids,_,_ in ds.plans(1,"B"):
        for ix in ids:
            h=ix[:,None]+np.arange(-7,1)
            for k,i in enumerate(ix):
                if i in ds.first:h[k,:7]=len(ds.state)+7*ds.first[i]+np.arange(7)
            ns.append(len(np.unique(h)))
    test=dict(checked=check,preflight_matches=True,split=data["splits"],first=len(ds.first),n_train=data['train_label_rows'],rows_per_micro=np.percentile(ns,[0,25,50,75,90,95,99,100]).tolist(),mean=float(np.mean(ns)),budget=data["protocol"]["budget"],fingerprint=T.file_hash(D/'indices/preflight.json'),at=T.stamp())
    T.json_write(D/'precheck.json',test)
    print(json.dumps(test))
