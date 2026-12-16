"""Build a frozen 50/8/8 B1 D cache from the accepted raw-recording indices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

SPLITS = ("train", "val", "test")
GROUPS = ("密集摆位", "多摆位", "纠偏")
VIEWS = ("overhead", "wrist")
QUOTA = {"train": (20,17,13), "val": (3,3,2), "test": (3,3,2)}


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True,
                            indent=1, allow_nan=False)+"\n", encoding="utf8")


def hash_file(p):
    h = sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4<<20), b""):
            h.update(b)
    return h.hexdigest()


def hash_array(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def expand(ranges):
    return np.array([i for a,b in ranges for i in range(a,b+1)], dtype=np.int64)


def deterministic_representatives(rows, count):
    """Select a spatially representative training subset, with episode rank as tie-break."""
    if len(rows) == count:
        return rows[:]
    point = np.array([r["start_xy_px"] for r in rows], dtype=float)
    d = np.linalg.norm(point[:,None] - point[None,:], axis=2)
    selected = [int(d.sum(axis=0).argmin())]
    for _ in range(1,count):
        near = d[:,selected].min(axis=1)
        near[selected] = -1.
        selected.append(int(near.argmax()))
    for _ in range(10):
        clusters = d[:,selected].argmin(axis=1)
        clusters[selected] = np.arange(count)
        proposed = []
        for j in range(count):
            ix = np.flatnonzero(clusters==j)
            proposed.append(int(ix[d[np.ix_(ix,ix)].sum(axis=1).argmin()]))
        if selected==proposed:
            break
        selected = proposed
    assert len(set(selected))==count
    return [rows[i] for i in sorted(selected)]


def split_episodes(audit, placements):
    candidates = read(audit/"train_candidates.json")
    mark = {x["reverse_rank"]:x for x in read(placements)}
    assert len(candidates)==96 and len(mark)==108
    rng = np.random.default_rng(42)
    result = {s:[] for s in SPLITS}
    selected = []
    for x in candidates:
        loc = mark[x["reverse_rank"]]
        assert x["id"].split("_")[1]==loc["start_time"]
        selected.append(dict(id=x["id"], reverse_rank=x["reverse_rank"],
                             group=x["group"], start_xy_px=loc["start_xy_px"]))
    for j,group in enumerate(GROUPS):
        rows = sorted((r for r in selected if r["group"]==group),key=lambda r:r["reverse_rank"])
        if group=="纠偏":
            strata = [[r for r in rows if r["reverse_rank"]<=40],
                      [r for r in rows if r["reverse_rank"]>40]]
            assert list(map(len,strata))==[10,7]
        else:
            coords = np.array([r["start_xy_px"] for r in rows])
            centered = coords-coords.mean(axis=0)
            _, vecs = np.linalg.eigh(centered.T @ centered)
            direction = vecs[:,-1]
            if direction[np.argmax(abs(direction))]<0:
                direction = -direction
            order = (centered@direction).argsort(kind="stable")
            strata = [[rows[i] for i in indices] for indices in np.array_split(order,3)]
        for sub in strata:
            val,test = rng.choice(len(sub),2,replace=False)
            result["val"].append(sub[val]); result["test"].append(sub[test])
        held = {r["id"] for k in ("val","test") for r in result[k]}
        available = [r for r in rows if r["id"] not in held]
        result["train"].extend(deterministic_representatives(available,QUOTA["train"][j]))
    used = set()
    for s,rows in result.items():
        rows.sort(key=lambda r:r['id'])
        assert tuple(sum(r["group"]==g for r in rows) for g in GROUPS)==QUOTA[s]
        ids = {r["id"] for r in rows}
        assert len(ids)==len(rows) and not used.intersection(ids)
        used.update(ids)
    reserves = sorted(r['id'] for r in selected if r['id'] not in used)
    assert len(reserves)==30
    return dict(seed=42, splits=result, reserve_ids=reserves, camera_position_units="320x240 overhead pixels",
                selection_method="Within dense/multiple start positions, stratify by first PCA coordinate into thirds; randomly draw one validation and one test per third. Within correction, draw one validation and one test each from ranks 30-40 and 41-49. From remaining candidates choose training spatial medoids seeded by farthest-point traversal.",
                candidate_index_sha256=hash_file(audit/"train_candidates.json"), placement_evidence_sha256=hash_file(placements))


def normalize(value, valid=None):
    lo,hi = np.percentile(value.astype(float), [1,99], axis=0)
    if valid is not None:
        lo[6],hi[6] = np.percentile(value[valid,6].astype(float),[1,99])
    return ((lo+hi)/2).tolist(),np.maximum((hi-lo)/2,[.01]*6+[1.]).tolist()


def decode(path):
    import cv2
    image = cv2.imread(str(path),cv2.IMREAD_COLOR)
    assert image is not None and image.shape==(480,640,3), path.name
    return cv2.resize(image,(192,144),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)


def build(args,dest,selection):
    import cv2
    cv2.setNumThreads(1)
    sys.path[:0] = [str(args.geometry), str(args.base)]
    import eef4geo as geo
    audit=read(args.audit/"episode_audit.json")
    audits={r["episode"]:r for r in audit}
    candidates={r['id']:r for r in read(args.audit/"train_candidates.json")}
    rows=[(split,r) for split in SPLITS for r in selection['splits'][split]]
    sizes=[candidates[r["id"]]["source_rows_inclusive"] for _,r in rows]
    offsets=np.r_[0,np.cumsum([b-a+1 for a,b in sizes])]
    n=int(offsets[-1])
    img=np.lib.format.open_memmap(dest/"images.npy",mode="w+",dtype=np.uint8,shape=(n,2,3,144,192))
    prefix=np.lib.format.open_memmap(dest/"prefix.npy",mode="w+",dtype=np.uint8,shape=(len(rows),7,2,3,144,192))
    state=np.empty((n,7),np.float32);command=np.empty_like(state)
    stamps=np.empty(n,np.int64); gap=np.empty(n,bool); valid=np.empty(n,bool)

    def process_episode(idx):
        split,r=rows[idx]
        eid=r["id"]; audited=audits[eid]; c=candidates[eid]
        root=args.recordings/eid
        a,b=sizes[idx];left,right=map(int,offsets[idx:idx+2])
        sl=slice(left,right)
        assert audited["decision"]=="accepted" and audited["training_rows_inclusive"]==[a,b]
        assert hash_file(root/"episode_summary.json")==audited["source_hashes"]["summary_sha256"]
        raw=(root/"alignment.jsonl").read_bytes()
        assert sha256(raw).hexdigest()==audited["source_hashes"]["alignment_sha256"]
        src=[json.loads(line) for line in raw.splitlines() if line]
        assert len(src)==audited['raw_pairs']
        raw_ts=np.array([x['sample_monotonic_ns'] for x in src], dtype=np.int64)
        seq=np.array([[x['cameras'][k]['sequence'] for k in VIEWS] for x in src],dtype=np.int64)
        skew=np.array([abs(x['cameras']['overhead']['monotonic_ns']-x['cameras']['wrist']['monotonic_ns']) for x in src],dtype=np.int64)
        dt=np.diff(raw_ts); ds=np.diff(seq,axis=0)
        assert np.all(dt>0) and np.all(ds>0)
        breaks=(dt>50_000_000)|(ds!=1).any(axis=1)
        assert np.array_equal(np.flatnonzero(breaks),expand(audited['mask']['ranges']['gap_after']))
        localgap=np.r_[breaks[a:b],True]
        gap[sl]=localgap;stamps[sl]=raw_ts[a:b+1]
        def vector(u,role):
            v=u[role]
            return [*v["joints_rad"],v["gripper_mm"]]
        state[sl]=[vector(x,'feedback') for x in src[a:b+1]]
        command[sl]=[vector(x,'target') for x in src[a:b+1]]
        assert np.isfinite(state[sl]).all() and np.isfinite(command[sl]).all()
        valid[sl]=True
        for key in ("gripper_negative","gripper_terminal"):
            flagged=expand(c[key])
            assert np.all((flagged>=a)&(flagged<=b))
            valid[left+flagged-a]=False
        assert np.array_equal(np.flatnonzero(command[sl,6]<0)+a,expand(c['gripper_negative']))
        ordinary=expand(c["valid_8x8_anchors"])
        quiet=set(expand(audited['mask']['ranges']['quiet']).tolist())
        actual=np.array([i for i in range(a+7,b-6) if i not in quiet and not breaks[i-7:i+7].any()],dtype=np.int64)
        assert np.array_equal(ordinary,actual) and len(ordinary)>0
        depth=0
        if c["optional_startup_anchor"] is not None:
            assert c["optional_startup_anchor"]==a and a>=7 and all(x['target'] is None for x in src[:a])
            preq=np.array([vector(x,'feedback') for x in src[a-7:a+1]])
            assert np.ptp(np.rad2deg(preq[:,:6]),axis=0).max()<=.15 and np.ptp(preq[:,6])<=.75
            for blocks in range(1,6):
                stop=a+8*blocks
                if stop>b+1 or breaks[a-7:stop-1].any() or max(skew[a-7:stop])>20_000_000:
                    break
                depth=blocks
            assert depth>=1
        camera=root/'episode0'/'camera'/'color'
        paths=sorted((camera/'overhead').glob('*.jpg'),key=lambda p:Decimal(p.stem))
        assert len(paths)==len(src) and all(abs(int(Decimal(p.stem)*10**9)-int(t))<=500 for p,t in zip(paths,raw_ts))
        files_wrist={p.name for p in (camera/'wrist').glob('*.jpg')}
        assert {p.name for p in paths}==files_wrist
        prefix[idx]=0
        start=a-7 if depth else a
        for i in range(start,b+1):
            name=paths[i].name
            out=prefix[idx,i-start] if i<a else img[left+i-a]
            for vi,view in enumerate(VIEWS):
                out[vi]=decode(camera/view/name)
        ep=dict(episode_id=eid,group=r['group'],reverse_rank=r['reverse_rank'],start_xy_px=r['start_xy_px'],
                row=idx,start=left,stop=right,split=split,windows=len(ordinary),source_rows_inclusive=[a,b],trim_lo=a)
        startup=dict(episode_id=eid,split=split,start_source_row=a,status='eligible' if depth else 'no_verified_prefix',
                     obs_rows_inclusive=[a-7,a] if depth else None,target_rows_inclusive=[a,a+7] if depth else None,
                     max_continuous_blocks_capped_at_5=depth)
        return ep,startup,ordinary+left-a

    with ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(process_episode,range(len(rows))))
    img.flush();prefix.flush();del img,prefix
    episodes,startup,anchors=zip(*results)
    arrays=dict(state=state,command=command,gripper_valid=valid,stamps_ns=stamps,gap_after=gap)
    labels=np.full((n,8,6),np.nan,dtype=np.float32)
    split_info={}
    geometry={}
    for split in SPLITS:
        js=[i for i,(s,r) in enumerate(rows) if s==split]
        ordinary=np.concatenate([anchors[j] for j in js])
        first={episodes[j]['start']:min(3,startup[j]['max_continuous_blocks_capped_at_5'])
               for j in js if startup[j]['status']=='eligible'}
        added=[i+8*k for i,depth in first.items() for k in range(depth)]
        ids=np.unique(np.r_[ordinary,np.array(added,dtype=np.int64)])
        q=state[ids,:6].astype(float)[:,None,:]
        target=command[ids[:,None]+np.arange(8),:6].astype(float)
        relative=geo.relative(q,target)
        geometry[split]=geo.check(q,target)
        labels[ids]=relative
        arrays[split]=ordinary
        arrays[split+'_first']=np.array(sorted(first),dtype=np.int64)
        ss=set(ordinary.tolist())
        middle=np.array([i for i in ordinary if (i+8 in ss) and (i+16 in ss) and not gap[i-7:i+23].any()],dtype=np.int64)
        if split=='train':
            assert len(first) and len(middle)
            arrays['relative_train_ids']=ids
            arrays['train_middle']=middle
            scale=np.maximum(np.percentile(abs(relative),99,axis=(0,1)),[1.,1.,1.,.01,.01,.01])
        frames=sum(episodes[j]['stop']-episodes[j]['start'] for j in js)
        split_info[split]=dict(episodes=len(js),frames=frames,windows=len(ordinary),startup=len(first),middle=len(middle),relative_label_rows=len(ids))
    arrays['relative']=labels
    for k,v in arrays.items():
        np.save(dest/(k+'.npy'),v,allow_pickle=False)
    train=state[:split_info['train']['frames']]
    state_center,state_scale=normalize(train)
    command_center,command_scale=normalize(command[:len(train)],valid[:len(train)])
    command_center[:6]=[0.]*6;command_scale[:6]=scale.tolist()
    normal=dict(state_center=state_center,state_scale=state_scale,command_center=command_center,command_scale=command_scale)
    write(dest/'selection.json',selection)
    write(dest/'normalization.json',normal)
    write(dest/'startup.json',startup)
    manifest=hash_file(dest/'selection.json')
    signature={s:hash_array(arrays[s].astype('<i8')) for s in SPLITS}
    metadata=dict(history=8,horizon=8,frames=n,episodes=episodes,splits=split_info,camera_order=list(VIEWS),
                  dataset_manifest_sha256=manifest,sampling_manifest_sha256=hash_file(args.audit/'train_candidates.json'),
                  image_shape=[n,2,3,144,192],gripper_invalid_rows=int((~valid).sum()),gap_after_true_rows=int(gap.sum()),
                  gap_after_semantics='gap_before_next_row_or_final_row_of_episode',index_sha256=signature,**normal)
    write(dest/'metadata.json',metadata)
    np.save(dest/'train_frames.npy',np.arange(len(train),dtype=np.int64),allow_pickle=False)
    hashset={f.name:hash_file(f) for f in sorted(dest.iterdir())}
    pre=dict(verified=True,splits=split_info,index_sha256=signature,geometry=geometry,relative_scale=scale.tolist(),
             relative_train_ids_sha256=hash_array(arrays['relative_train_ids'].astype('<i8')),
             relative_train_labels_sha256=hash_array(labels[arrays['relative_train_ids']].astype('<f4')),
             normalization_source='50 training episodes; gripper command excludes flagged rows; relative P99 over unique ordinary and up-to-three-block startup anchors',
             geometry_code_sha256=hash_file(Path(geo.__file__)),dataset_manifest_sha256=manifest,hashes=hashset)
    write(dest/'preflight.json',pre)
    print(json.dumps(dict(cache_ready=True,splits=split_info,source=manifest,scale=scale.tolist())),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('audit','placements','run','recordings','base','geometry'):
        ap.add_argument('--'+name,type=Path,required=name in ('audit','placements','run'))
    ap.add_argument('--split-only',action='store_true')
    args=ap.parse_args()
    selection=split_episodes(args.audit,args.placements)
    if args.split_only:
        args.run.mkdir(exist_ok=True,parents=True)
        file=args.run/'split_preview.json'
        if file.exists():
            assert read(file)==selection
        else:
            write(file,selection)
        print(json.dumps({s:[r['reverse_rank'] for r in selection['splits'][s]] for s in SPLITS}))
        return
    if any(v is None for v in (args.recordings,args.geometry,args.base)):
        ap.error('The cache build requires --recordings, --geometry, and --base')
    args.run.mkdir(exist_ok=True,parents=True)
    dest=args.run/'cache'
    if dest.exists():
        p=read(dest/'preflight.json')
        assert p['verified'] and read(dest/'selection.json')==selection
        assert all(hash_file(dest/k)==v for k,v in p['hashes'].items())
        print(json.dumps(dict(verified_existing_cache=True,splits=p['splits'])))
        return
    with TemporaryDirectory(dir=args.run,prefix='.stage-b1-data-') as tmp:
        stage=Path(tmp)/'cache';stage.mkdir()
        build(args,stage,selection)
        stage.rename(dest)

if __name__=='__main__':
    main()
