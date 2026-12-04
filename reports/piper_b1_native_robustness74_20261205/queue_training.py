"""Run one matched 25,200-step training and then score the frozen readouts."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

def main(work,out,domain,trial,reference,pose,bounded,required_free_mib):
    lock=(out/"job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def record(stage,**extras):
        info=dict(stage=stage,observed_at=stamp(),**extras)
        tmp=out/"queue.tmp"
        tmp.write_text(json.dumps(info,indent=2)+"\n")
        tmp.replace(out/"queue.json")
        print(json.dumps(info),flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",CUDNN_CONV_WSCAP_DBG="384",OMP_NUM_THREADS="2",
        CUDA_VISIBLE_DEVICES="0",PYTHONPATH=str(work/"offline_diagnostics/b1_ode_lerobot_20261123/code/reference"))
    def run(logfile,script,*args):
        with (out/logfile).open("a") as f:
            subprocess.run([sys.executable,"-Bu",str(out/script),*map(str,args)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        run("setup_check.log","train_augmented.py","check")
        mask=["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"]
        while True:
            free=int(subprocess.check_output(mask,text=True).strip())
            if free>=required_free_mib:
                time.sleep(10)
                if int(subprocess.check_output(mask,text=True).strip())>=required_free_mib:
                    break
            record("waiting_for_gpu",free_mib=free,required_free_mib=required_free_mib)
            time.sleep(45)
        for mode in ("smoke","train"):
            record(mode)
            flags=["--bounded"] if bounded else []
            run(mode+".log","train_augmented.py",mode,"--work",work,"--dest",out,*flags)
        progress=json.loads((out/"run/progress.json").read_bytes())
        assert progress["completed_epochs"]==50 and progress["global_step"]==25200
        record("offline_evaluation",global_step=progress["global_step"])
        run("evaluate.log","evaluate_augmented.py",work,out,domain,trial,reference,pose)
        record("complete",global_step=progress["global_step"])
    except Exception as exc:
        record("failed",error=str(exc))
        raise

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("work","out","domain","trial","reference","pose"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--bounded",action="store_true")
    ap.add_argument("--required-free-mib",type=int,default=18_000)
    main(**vars(ap.parse_args()))
