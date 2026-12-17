from pathlib import Path
import sys,subprocess
for a in [['aligned.py'],['aligned_eval.py','select'],['aligned_eval.py','evaluate'],['aligned_measure.py'],['aligned_verify.py'],['stress_aligned.py']]:
    print('Running',a,flush=True)
    subprocess.run([sys.executable,'-B','-u',Path(__file__).parent/a[0],sys.argv[1],*a[1:]],check=True)
print('completed')
