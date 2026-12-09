"""Run each phase sequentially and log it under the variant's run directory."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys


def main(project, run):
    code=run/"code"
    i1=run.parent/"i1_ode_v3_bc_20261207"
    i1_eef=run.parent/"i1_train50_ode_eef_abcd_20261208"
    camera=project/"agilex_data_tools/piper_test_console_pika_b1_full_v1/wrist_camera.json"
    with (run/"pipeline.lock").open("a") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        command=[str(code/"b1train.py"),str(run),str(i1),str(i1_eef)]
        follow = [
            ("cache_verify",[code/"verify_state.py",project,"before"]),
            ("preflight",[*command,"preflight"]),
            ("plan_identity",[code/"verify_state.py",project,"preflight"]),
            ("smoke",[*command,"smoke"]),
            ("training",[*command,"train"]),
            ("selection",[code/"b1eval.py",run,i1,i1_eef,"--camera",camera]),
            ("final_audit",[code/"verify_state.py",project,"final"]),
        ]
        for name, args in follow:
            print(json.dumps(dict(stage=name,utc=datetime.now(timezone.utc).isoformat())),flush=True)
            with (run/(name+".log")).open("a") as out:
                subprocess.run([sys.executable,"-B",*map(str,args)],stdout=out,stderr=subprocess.STDOUT,check=True)
        print(json.dumps(dict(complete=True)),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))
