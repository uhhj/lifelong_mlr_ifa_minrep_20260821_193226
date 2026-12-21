"""Single locked head, same 50/8/8 split. Predictions precede metrics and synthetic probes."""
from choose35 import *
def locked():
    u=read(D/'lock.json');file=D/'release_bridge.pt'
    assert sha(file)==u['export'] and sha(D/'selection.json')==u['selection']
    assert all(sha(D/k)==v for k,v in u['protected_files'].items())
    return torch.jit.load(str(file),map_location='cpu').eval()
@torch.no_grad()
def main():
    init()
    u=read(D/'lock.json')
    assert json.loads(json.dumps(audit()))==u['model']
    net=locked()
    res={}
    for sp in ['train','val','test']:
        a=data(sp)
        y=criteria(net,a)
        if sp=='val':assert y==read(D/'selection.json')['scores'][u['selected']]
        res[sp]=y
        print(sp,json.dumps({k:v for k,v in y.items()if k!='rows'}),flush=True)
    save('heldout',res)
    print('PASS')
if __name__=='__main__':main()