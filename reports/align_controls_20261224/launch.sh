#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="$PWD/env/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
test ! -e started.json && test ! -e controller.exit || exit 5
status=0
env/bin/python -Bu queue_run.py "$1" >logs/controller.log 2>&1 || status=$?
echo "$status" > controller.exit
test "$status" = 0 || exit "$status"
env/bin/python -Bu - <<'PY'
import subprocess,os,sys,json,pathlib
from prepare import *
for name in js('started.json')['jobs']:
 d=ROOT/'cases'/name
 key,sel=name.rsplit('_',1)
 env=dict(os.environ,RUN_LOCK=js(ROOT/'shared'/key/'READY.json')[sel],CUDA_VISIBLE_DEVICES='')
 with (ROOT/'logs'/('verify-'+name+'.log')).open('x') as f:
  rc=subprocess.call([sys.executable,'-Bu','final_cpu.py',name],env=env,stdout=f,stderr=subprocess.STDOUT)
 (d/'verify.exit').write_text(str(rc)+'\n')
assert all((ROOT/'cases'/k/'verify.exit').read_text().strip()=='0' for k in js('started.json')['jobs'])
subprocess.run([sys.executable,'-Bu','verify.py'],check=True,env=env)
PY
echo 0 > verification.exit
