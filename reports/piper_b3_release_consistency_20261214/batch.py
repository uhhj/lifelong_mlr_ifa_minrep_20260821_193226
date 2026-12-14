import sys,subprocess
for name in ('replay_finish.py','retreat_probe.py'):
    subprocess.run([sys.executable,'-B','-u',name,sys.argv[1]],check=True)
print('complete')