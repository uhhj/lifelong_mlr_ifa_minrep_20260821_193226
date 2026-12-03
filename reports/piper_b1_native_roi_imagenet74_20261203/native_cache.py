"""Rebuild overhead pixels from the fixed 74 training episodes and check frame identity."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from native_view import ROI, SIZE, overhead_chw


def read(f):
    return json.loads(f.read_bytes())


def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4<<20),b''):
            h.update(data)
    return h.hexdigest()


def episode_paths(work,ep,stamps):
    rec=work/'recordings'/ep['id']/'episode0/camera/color/overhead'
    files=sorted(rec.glob('*.jpg'),key=lambda q:Decimal(q.stem))
    times=np.array([int(Decimal(p.stem)*10**9) for p in files])
    i=np.searchsorted(times,stamps[0])
    i=min([k for k in (i-1,i) if 0<=k<len(times)],key=lambda k:abs(times[k]-stamps[0]))
    n=len(stamps)
    assert i+n<=len(times) and np.max(np.abs(stamps-times[i:i+n]))<=502
    return files[i:i+n]


def main(work,dest):
    cv2.setNumThreads(1)
    base=work/'offline_diagnostics/b1_spatial74_20261202'
    cache=base/'ode_cache'
    meta=read(cache/'metadata.json')
    assert meta['manifest_sha256']==checksum(base/'manifest.json')=='7419b019b5efb4c6cd7ae2829a97d6ca5d1063178faa41b5533dec0c936e7205'
    stamps=np.load(cache/'stamps_ns.npy',mmap_mode='r')
    orig=np.load(cache/'head_camera.npy',mmap_mode='r')
    assert len(meta['episodes'])==74 and len(orig)==16126
    out=dest/'ode_cache'
    out.mkdir(exist_ok=True)
    for source in cache.iterdir():
        if source.name=='head_camera.npy':continue
        target=out/source.name
        if not target.exists():target.symlink_to(source)
    tmp=out/'head_camera.partial.npy'
    rawout=np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(len(orig),3,SIZE[1],SIZE[0]))
    def convert(ep):
        start,end=ep['start'],ep['stop']
        files=episode_paths(work,ep,stamps[start:end])
        for i,file in enumerate(files,start):
            frame=cv2.imread(str(file))
            assert frame.shape==(480,640,3)
            again=cv2.resize(cv2.copyMakeBorder(frame,80,80,0,0,cv2.BORDER_CONSTANT),(128,128),interpolation=cv2.INTER_AREA)
            assert np.array_equal(again[:,:,::-1].transpose(2,0,1),orig[i]),(ep['id'],i)
            rawout[i]=overhead_chw(frame)
        return end-start
    with ThreadPoolExecutor(max_workers=5) as pool:
        assert sum(pool.map(convert,meta['episodes']))==len(orig)
    rawout.flush()
    del rawout
    tmp.replace(out/'head_camera.npy')
    result=dict(training_rows=len(orig),training_episodes=74,verified_timestamp_and_original_pixels=len(orig),
                roi=ROI,size=SIZE,cache_sha256=checksum(out/'head_camera.npy'))
    (dest/'native_cache_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(__file__).resolve().parent)
