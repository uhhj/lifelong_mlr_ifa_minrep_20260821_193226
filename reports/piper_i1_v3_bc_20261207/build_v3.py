"""Build a standalone v3 model-ready dataset and an independent training cache.

Usage: python -B build_v3.py PROJECT RUN
RUN/code/startup_index.json is the reviewed, chronological 77-row sidecar.
"""
import concurrent.futures
from decimal import Decimal
import fcntl
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

V3 = "I1_20261206_77_v3"
INDEX = "1e16de6f892464a6e0d93b1c9b859d56586fdf2f18a0572e0db3b0d0246b4db3"
DATA_CODE = "d33530fbc879270288c5c6bf7763ab17f289aa8e0a2654173777ddb0807e9772"
META = "315d7742701f830acb4456b113fb5eba66c900ed3850ae573c5d8e3a8c4b56b5"
COUNTS = {"train": [49,48,45,45,44], "val": [7,6,6,6,6], "test": [8,8,8,8,8]}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = sha256()
    with path.open("rb") as file:
        for b in iter(lambda: file.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def emit(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def dump(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def file_copy(src, dst):
    check(src.is_file() and not src.is_symlink(), "Expected regular source: " + src.name)
    with src.open("rb") as a, dst.open("xb") as b:
        try:
            fcntl.ioctl(b.fileno(), 0x40049409, a.fileno())  # FICLONE, independent inodes
        except OSError:
            b.seek(0)
            b.truncate()
            a.seek(0)
            shutil.copyfileobj(a, b, 4 << 20)
    check(not os.path.samefile(src, dst), "Cache must not alias its source")


def verify_dir(folder, hashes):
    check(folder.is_dir() and not folder.is_symlink(), "Missing regular folder: " + folder.name)
    for name, expected in hashes.items():
        file = folder / name
        check(file.is_file() and not file.is_symlink() and digest(file) == expected,
              f"Existing content differs, refusing to replace: {file.name}")


def vec(row, field):
    item = row[field]
    return [*item["joints_rad"], item["gripper_mm"]]


def unpack(b):
    arr = np.load(io.BytesIO(b), allow_pickle=False)
    if arr.dtype.names is not None:
        arr = arr["data"]
    return arr.ravel()


def rgb(b):
    im = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
    check(im is not None and im.shape == (480,640,3), "Bad image")
    return cv2.resize(im, (192,144), interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)


def source_check(entry, record, proposed, raw, base, images, prefix):
    key = record.name
    start = record.start
    c, last = entry["source_rows_inclusive"]
    source = raw / key
    check(digest(source / "episode_summary.json") == entry["source_summary_sha256"], key)
    blob = (source / "alignment.jsonl").read_bytes()
    check(sha256(blob).hexdigest() == entry["source_alignment_sha256"], key)
    lines = blob.splitlines(keepends=True)
    check(len(lines) == entry["recorded_pairs"] and last-c+1 == len(record.state) and
          sha256(b"".join(lines[c:last+1])).hexdigest() == entry["alignment_sha256"], key)
    rows = [json.loads(b) for b in lines[:c+40]]
    check(all(x["feedback"] is not None for x in rows) and
          all(x["target"] is None for x in rows[:c]), "Unexpected prefix signals: " + key)
    t = np.array([x["sample_monotonic_ns"] for x in rows], dtype=np.int64)
    views = ("overhead", "wrist")
    times = np.array([[x["cameras"][v]["monotonic_ns"] for v in views] for x in rows])
    seq = np.array([[x["cameras"][v]["sequence"] for v in views] for x in rows])
    good = (np.diff(t)>0) & (np.diff(t)<=50_000_000) & (np.diff(seq,axis=0)==1).all(axis=1)
    skew = np.abs(times[:,0]-times[:,1])
    def continuous(stop):
        return c>=7 and stop<=len(rows) and good[c-7:stop-1].all() and (skew[c-7:stop]<=20_000_000).all()
    history = [vec(row, "feedback") for row in rows[max(0,c-7):c+1]]
    q = np.asarray(history)
    check(np.isfinite(q).all() and np.array_equal(q[-1].astype(np.float32),record.state[0]), key)
    quiet = np.ptp(np.rad2deg(q[:,:6]),axis=0).max() <= .15 and np.ptp(q[:,6]) <= .75
    depth = sum(bool(quiet and continuous(c+8*k)) for k in range(1,6))
    status = ("eligible" if depth else "short_history" if c<7 else
              "history_gap" if not continuous(c+1) else "first_chunk_gap")
    computed = dict(episode_id=key, split=record.split, start_source_row=c, status=status,
                    obs_rows_inclusive=[c-7,c] if depth else None,
                    target_rows_inclusive=[c,c+7] if depth else None,
                    max_continuous_blocks_capped_at_5=depth)
    check(proposed == computed, f"Startup index mismatch: {key}")
    if depth:
        check(not record.gap_after[:8*depth-1].any(), "Startup chain crossed a gap")
    folder = source / "episode0"
    stems = sorted((p.stem for p in (folder / "camera/color/overhead").glob("*.jpg")), key=Decimal)
    check(len(stems)==len(lines), key)
    for i, row in enumerate(rows[:c+1]):
        stem = stems[i]
        check(abs(int(Decimal(stem)*10**9)-int(t[i]))<=500, key)
        fb = unpack((folder / "array/float32/follower_feedback" / (stem+".npy")).read_bytes())
        check(np.allclose(fb, vec(row,"feedback"), rtol=1e-7, atol=1e-9), key)
        for view, name in enumerate(views):
            pic = rgb((folder / "camera/color" / name / (stem+".jpg")).read_bytes())
            if i == c:
                check(np.array_equal(pic, images[start,view]), "First camera row differs: " + key)
            elif depth and i >= c-7:
                prefix[i-c+7,view] = pic
    # Reconstruct the original four-stream hash in the exporter's order.
    v2 = base / "episodes" / key / "episode0"
    h = sha256()
    total = count = 0
    routes = ("camera/color/overhead","camera/color/wrist",
              "array/float32/follower_target","array/float32/follower_feedback")
    for j, route in enumerate(routes):
        names = [p.stem + (".jpg" if j<2 else ".npy") for p in record.camera_files[0]]
        if j<2:
            names.append("config.json")
        for idx, name in enumerate(names):
            b = (v2 / route / name).read_bytes()
            h.update(f"{route}/{name}\t{len(b)}\t{sha256(b).hexdigest()}\n".encode())
            total += len(b)
            count += 1
            if name == "config.json":
                continue
            if j<2:
                check(np.array_equal(rgb(b),images[start+idx,j]), f"Cache pixel mismatch: {key}/{idx}")
            else:
                expected = record.command[idx] if j==2 else record.state[idx]
                check(np.array_equal(unpack(b).astype(np.float32),expected), f"Vector mismatch: {key}/{idx}")
    check(h.hexdigest()==entry["stream_content_sha256"] and count==entry["stream_file_count"]
          and total==entry["stream_bytes"], "Stream digest mismatch: " + key)
    return count


def main(project,run):
    os.umask(0o077)
    cv2.setNumThreads(1)
    tools = project / "agilex_data_tools"
    sets = tools / "expert_sets"
    raw,base,output = tools / "recordings", sets / "I1_20261206_77_v2", sets / V3
    prior = project / "offline_diagnostics/i1_ode_state_20261207"
    src, dest = prior / "cache", run / "cache"
    check(src.resolve()!=dest.resolve() and src.resolve()!=output.resolve(),"Overlapping dataset paths")
    module_file = prior / "code/data.py"
    if (run / "code/v2_data.py").is_file():
        module_file = run / "code/v2_data.py"
    check(sha256(module_file.read_text(encoding="utf-8-sig").strip().encode()).hexdigest()==DATA_CODE,
          "Original v2 index implementation changed. Supply verified code/v2_data.py")
    spec = importlib.util.spec_from_file_location("frozen_i1_v2_data",module_file)
    data = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = data
    spec.loader.exec_module(data)
    index = json.loads((run / "code/startup_index.json").read_text(encoding="utf-8-sig"))
    check(sha256(json.dumps(index,sort_keys=True,separators=(",",":")).encode()).hexdigest()==INDEX,
          "Startup sidecar changed")
    check(digest(src / "metadata.json")==META, "Frozen v2 metadata changed")
    emit(stage="index")
    records = data.scan(base)
    arrays,meta = data.cache_arrays(records)
    data.check_cache(src,records,arrays,meta)
    check(len(records)==len(index)==77 and meta["gripper_invalid_rows"]==309,"Unexpected source inventory")
    inventory = sorted(json.loads((base / "manifest.json").read_bytes())["episodes"],
                       key=lambda x:x["episode_id"])
    masks = json.loads((base / "sampling_manifest.json").read_bytes())["episodes"]
    prefix = np.zeros((77,7,2,3,144,192),dtype=np.uint8)
    files = ["metadata.json","images.npy"] + [k+".npy" for k in arrays]
    size = sum((src / f).stat().st_size for f in files) + prefix.nbytes + (16<<20)
    required = {}
    for parent,final in ((sets,output),(run,dest)):
        if not final.exists():
            device = parent.stat().st_dev
            required[device] = required.get(device,0)+size
            check(shutil.disk_usage(parent).free>=required[device],f"Need {required[device]} bytes for independent copies")
    images = np.load(src / "images.npy", mmap_mode="r", allow_pickle=False)
    def work(i):
        return source_check(inventory[i],records[i],index[i],raw,base,images,prefix[i])
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for n, k in enumerate(pool.map(work,range(len(records))),1):
            total += k
            if n%5==0 or n==77:
                emit(stage="source_verification",episodes=n)
    support = {}
    for split in COUNTS:
        local = [x for x in index if x["split"]==split]
        support[split] = [sum(x["max_continuous_blocks_capped_at_5"]>=k for x in local) for k in range(1,6)]
        check(support[split]==COUNTS[split],"Wrong startup counts")
    check(sum(x["start_source_row"] for x in index)==1565 and total==63442,"Unexpected data counts")
    fbuf = io.BytesIO()
    np.save(fbuf,prefix,allow_pickle=False)
    extras = {"prefix.npy":fbuf.getvalue(),"startup.json":dump(index)}
    hashes = {name:digest(src / name) for name in files}
    hashes.update({k:sha256(v).hexdigest() for k,v in extras.items()})
    snapshot = {"base_manifest.json":data.DATA_SHA,"sampling_manifest.json":data.MASK_SHA}
    snapshot.update({x["mask"]:x["mask_sha256"] for x in masks})
    report = dict(index_verified=True, set_name=V3, format="I1 model-ready v3 eight-frame startup sidecar",
                  base_manifest_sha256=data.DATA_SHA, sampling_manifest_sha256=data.MASK_SHA,
                  base_metadata_sha256=META, frames=meta["frames"], splits=meta["splits"],
                  index_sha256=meta["index_sha256"], cache_sha256=hashes, startup_support_by_blocks=support,
                  verified_base_stream_files=total, gripper_invalid_rows=meta["gripper_invalid_rows"],
                  prefix_observation_rows=448, raw_prefix_rows_checked=1565,
                  startup_anchor="state[episode.start, :6]", prefix_order="metadata.episodes",
                  invalid_prefix="zero storage only, not an observation; check startup.json status",
                  new_single_window_counts={s:len(arrays[s])+support[s][0] for s in COUNTS})
    manifest = dump(report)
    emit(stage="snapshot")
    if not output.exists():
        with TemporaryDirectory(dir=sets,prefix=".v3-build-") as tmp:
            stage = Path(tmp) / "ready"
            cache = stage / "cache"
            cache.mkdir(parents=True)
            (stage/"sampling").mkdir()
            for k in snapshot:
                file_copy(base / ("manifest.json" if k=="base_manifest.json" else k),stage/k)
            for k in files:
                file_copy(src/k,cache/k)
            for k,v in extras.items():
                (cache/k).write_bytes(v)
            (stage/"manifest.json").write_bytes(manifest)
            verify_dir(cache,hashes)
            verify_dir(stage,snapshot)
            check(not output.exists() and not output.is_symlink(),"v3 appeared concurrently")
            stage.rename(output)
    check(not output.is_symlink() and (output/"manifest.json").read_bytes()==manifest,
          "Different v3 already exists; no replacement made")
    verify_dir(output,snapshot)
    verify_dir(output/"cache",hashes)
    emit(stage="training_cache")
    if not dest.exists():
        with TemporaryDirectory(dir=run,prefix=".v3-cache-") as tmp:
            copy = Path(tmp) / "ready"
            copy.mkdir()
            for name in hashes:
                file_copy(output/"cache"/name,copy/name)
            verify_dir(copy,hashes)
            check(not dest.exists() and not dest.is_symlink(),"Run cache appeared concurrently")
            copy.rename(dest)
    verify_dir(dest,hashes)
    for name in files:
        check(not os.path.samefile(src/name,dest/name), "Run cache aliases v2")
    check(np.array_equal(np.load(dest/"prefix.npy",mmap_mode="r",allow_pickle=False),prefix),"Prefix recheck")
    check(json.loads((dest/"startup.json").read_bytes())==index,"Sidecar recheck")
    report["v3_manifest_sha256"] = sha256(manifest).hexdigest()
    result = run / "preflight.json"
    if not result.exists():
        with TemporaryDirectory(dir=run,prefix=".v3-receipt-") as tmp:
            temp = Path(tmp)/"preflight.json"
            temp.write_bytes(dump(report))
            os.link(temp,result)
    check(not result.is_symlink() and result.read_bytes()==dump(report),"Existing preflight differs")
    emit(stage="complete",**report)


if __name__=="__main__":
    sys.dont_write_bytecode=True
    main(*(Path(x).resolve(strict=True) for x in sys.argv[1:3]))
