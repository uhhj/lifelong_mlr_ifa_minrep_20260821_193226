from inputs import *
import correction,subprocess,hashlib
def run(script):subprocess.run([sys.executable,'-B',script,str(s)],check=True)
if __name__=='__main__':
    print(correction.build(),flush=True)
    run('continuous.py')
    run('replay.py')
    from baseline import check
    before=rd(root/'baseline.json')
    now=check()
    assert now['sources']==before['sources'] and now['weights']==before['weights']
    print('verified',flush=True)
