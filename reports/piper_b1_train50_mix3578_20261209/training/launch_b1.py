"""Run the requested B1 stages using the frozen I1 D code on the recording host."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse,json,os,subprocess,sys

def execute(name,args):
    print(json.dumps(dict(stage=name,at=datetime.now(timezone(timedelta(hours=8))).isoformat())),flush=True)
    subprocess.run([sys.executable,'-B',*map(str,args)],check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('recordings',type=Path)
    parser.add_argument('run',type=Path)
    parser.add_argument('stage',choices=['data','train','eval'])
    args=parser.parse_args()
    run,rec=args.run,args.recordings
    project=rec.parents[1]
    base=project/'offline_diagnostics/i1_ode_v3_bc_20261207'
    abcd=project/'offline_diagnostics/i1_train50_ode_eef_abcd_20261208'
    if args.stage=='data':
        execute('split_and_cache',[run/'code/b1data.py','--recordings',rec,'--audit',project/'diagnostics/b1_train_audit_20261209/results',
                '--geometry',abcd/'code','--base',base/'code','--placements',run/'code/placement_evidence.json','--run',run])
    if args.stage=='train':
        for stage in ['preflight','smoke','train']:
            execute(stage,[run/'code/b1train.py',run,base,abcd,stage])
    if args.stage=='eval':
        execute('select_then_test',[run/'code/b1eval.py',run,base,abcd,'--camera',rec.parent/'piper_test_console_pika_b1_full_v1/wrist_camera.json'])
    print(json.dumps(dict(completed=args.stage)),flush=True)

if __name__=='__main__':main()
