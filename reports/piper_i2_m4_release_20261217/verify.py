from pathlib import Path
import subprocess,sys
for name in ('m4','field','stress','stream'):
    print(name,flush=True)
    subprocess.run([sys.executable,'-B','-u',name+'.py',*sys.argv[1:]],check=True)
print('complete')
