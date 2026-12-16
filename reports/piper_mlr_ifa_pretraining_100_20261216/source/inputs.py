"""Read-only fingerprints of the frozen source inputs and GOAL initialization."""
from pathlib import Path
import hashlib,os,json,sys,time
ROOT=Path(__file__).resolve().parent
TOOLS=ROOT.parents[1]
DIAG=TOOLS.parent/'offline_diagnostics'
REF=ROOT.parent/'b123_goal_v1'
CACHE=[DIAG/(k+'/cache') for k in ['b1_d_train50_20261209','i1_ode_v3_bc_20261207','b3_drawer_state4_20261209']]
SUB=TOOLS/'expert_sets/I1_20261206_v3_train50_20261208'
SOURCES=[CACHE[0],SUB,CACHE[2]]
NAMES=['B1','I1','B3']
SPLITS=['train','val','test']
TASKS=['pick up the wooden block and place it in the blue dish on the left',
       'pick up the wooden block and place it in the pink dish in the middle',
       'pull the drawer open by its handle']
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for block in iter(lambda:s.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def read(f):return json.loads(f.read_bytes())
def dump(name,r):
    tmp=ROOT/(name+'.tmp')
    tmp.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,ROOT/name)
def main():
    import torch,transformers
    GOAL_SHA='241d3370acfc04d694df04256956a97aa13cfdc2e651cf258d338f8e72988be7'
    TOKEN_SHA='a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4'
    class EasyDict(dict):pass
    print('versions',torch.__version__,transformers.__version__,torch.cuda.get_device_name(0))
    goal=REF/'goal_multitask_model_ep96.pth'
    token=REF/'clip_tokenizer_goal.json'
    assert sha(goal)==GOAL_SHA and sha(token)==TOKEN_SHA
    with torch.serialization.safe_globals([(EasyDict,"easydict.EasyDict")]):
        check=torch.load(goal,map_location='cpu',weights_only=True)
    cfg=check['cfg']['policy']
    lora=[k for k in check['state_dict'] if 'lora_A' in k]
    print('checkpoint',cfg['rank'],cfg['alpha'],len(lora),lora[:1],lora[-1:])
    assert cfg['rank']==8 and len(lora)==48
    assert sha(SUB/'hashes.json')=='ece373b3dba86561c305220c315764a719b276e9d13ac2b32a2b73bbffd6b2f7'
    assert all(sha(SUB/k)==v for k,v in read(SUB/'hashes.json').items())
    fingerprints={}
    for task,cache,source in zip(NAMES,CACHE,SOURCES):
        key=sha(source/'selection.json')
        assert key=={'B1':'cd75a07da243658158b72e4c1d32ad53687a7c0d150481d1d53656fc3229b8f9','I1':'3a38e5d6dee3fcfbcb3a577cf7042adb02df630065224360e8a9bdd2ded3b370','B3':'064cf99a6452a5037d375e0a97868e690e889c6d46e97b21a1fcfeaf5d850faa'}[task]
        t=time.time()
        v={n:sha(cache/n) for n in ['metadata.json','state.npy','command.npy','gripper_valid.npy','gap_after.npy','stamps_ns.npy','prefix.npy','startup.json','images.npy']}
        if task=='I1':assert all(read(SUB/'selection.json')['source'][k]==s for k,s in v.items())
        else:assert key==read(cache/'metadata.json')['dataset_manifest_sha256']
        fingerprints[task]=dict(selection=key,cache=v,indices={n:sha(source/(n+'.npy')) for n in SPLITS+[s+'_first' for s in SPLITS]})
        print(task,'verified',round(time.time()-t,1))
    dump('inputs.json',dict(data=fingerprints,goal=GOAL_SHA,tokenizer=TOKEN_SHA,code=sha(ROOT/'inputs.py')))
if __name__=='__main__':main()
