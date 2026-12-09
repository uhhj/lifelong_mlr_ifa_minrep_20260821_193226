"""Run all four matched B3 ablations and verify the final split and source evidence."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import b1data


MODES=("full","noise","zero","none")


def read(path):
    return json.loads(path.read_bytes())


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def log(stage,**values):
    print(json.dumps(dict(stage=stage,at=stamp(),**values),ensure_ascii=False),flush=True)


def launch(work, mode, stage, args):
    directory=work/"variants"/mode
    env=dict(os.environ,B3_STATE_MODE=mode,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    command=[sys.executable,"-B",*map(str,args)]
    with (directory/(stage+".log")).open("a") as output:
        log(stage,mode=mode)
        subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=env,check=True)


def status_path(work,mode):
    return work/"variants"/mode/("D" if mode=="none" else "C")


def after(project,recordings,work):
    variants=work/"variants"
    sampling={}
    final={}
    for mode in MODES:
        run=variants/mode
        path=status_path(work,mode)
        st=read(path/"status.json")
        actual=read(path/"history.json")
        assert st["stage"]=="complete" and st["steps"]==16050 and len(actual)==50
        for filename,h in st["sha"].items():
            assert b1data.hash_file(path/filename)==h
        sampling[mode]=[(r["rows"],r["sample_counts"],r["sampling_sha256"]) for r in actual]
        assert len(actual)==50 and all(r["steps"]==321*(i+1) for i,r in enumerate(actual))
        test=read(run/"evaluation/test_results.json")
        val=read(run/"evaluation/validation_scores.json")
        assert len(val)==10 and val[0]["epoch"]==5 and val[-1]["epoch"]==50
        winner=min(val,key=lambda z:tuple(z[k] for k in test["locked"]["rule"]))
        assert test["mode"]==mode and test["epoch"]==winner["epoch"] and test["weight"]==winner["weight"]
        assert len(test["episodes"])==8
        final[mode]=dict(winner=test["locked"],test=test["summary"],by_episode=test["episodes"],validation=val)
    assert all(sampling[m]==sampling["full"] for m in MODES)
    assert all([r["rank"] for r in final[m]["by_episode"]]==[r["rank"] for r in final["full"]["by_episode"]] for m in MODES)
    source=read(work/"audit/source_fingerprints.json")
    for item in source:
        p=recordings/item["episode"]
        assert b1data.hash_file(p/"episode_summary.json")==item["summary_sha256"]
        assert b1data.hash_file(p/"alignment.jsonl")==item["alignment_sha256"]
    for file,h in read(work/"cache/preflight.json")["hashes"].items():
        assert b1data.hash_file(work/"cache"/file)==h
    return dict(checked_at=stamp(),figures=final,matched_sampling_epochs=50,
        sampling=read(status_path(work,"full")/"sampling_totals.json"),source_entries_verified=len(source),
        cache_files_verified=len(read(work/"cache/preflight.json")["hashes"]))


def main(project,recordings,work):
    code=work/"code"
    variant=work/"variants"
    base=work.parent/"i1_ode_v3_bc_20261207"
    geometry=work.parent/"i1_train50_ode_eef_abcd_20261208"
    while not (work/"data_summary.json").is_file():
        text=(work/"data.log").read_text(errors="replace")
        if "Traceback (most recent call last)" in text:
            raise RuntimeError("Data preparation failed. Check data.log")
        time.sleep(4)
    with (work/"pipeline.lock").open("a") as marker:
        fcntl.flock(marker,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for mode in MODES:
            d=variant/mode
            d.mkdir(parents=True,exist_ok=True)
            link=d/"cache"
            if not link.exists():
                link.symlink_to(work/"cache",target_is_directory=True)
            assert link.resolve()==(work/"cache").resolve()
            args=[code/"b1train.py",d,base,geometry]
            for stage in ("preflight","smoke"):
                launch(work,mode,stage,[*args,stage])
        plans=[read(variant/m/"preflight.json") for m in MODES]
        assert all(p["epoch_plan"]==plans[0]["epoch_plan"] and p["relative_label_sha256"]==plans[0]["relative_label_sha256"]
                   and p["protocol"]["indices"]==plans[0]["protocol"]["indices"] for p in plans)
        log("all_smokes_passed")
        available=4
        with ThreadPoolExecutor(max_workers=available) as pool:
            tasks=[pool.submit(launch,work,m,"train",[code/"b1train.py",variant/m,base,geometry,"train"]) for m in MODES]
            for t in tasks:
                t.result()
        for mode in MODES:
            launch(work,mode,"evaluate",[code/"b3eval.py",variant/mode,work,base,geometry])
        final=after(project,recordings,work)
        b1data.write(work/"final_audit.json",final)
        log("complete")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:4]))
