from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
for a in [['play.py','val'],['score.py','val'],['play.py','test'],['score.py','test'],['audit.py'],['intervene.py'],['usb_journal.py']]:
    print('Start',a,flush=True)
    subprocess.run([sys.executable,'-B','-u',here/a[0],sys.argv[1],*a[1:]],cwd=here,check=True)
print('complete')
