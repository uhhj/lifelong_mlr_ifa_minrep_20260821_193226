"""Run only after model selection. Original frozen encoder, export to the study directory."""
from windows import *
import encode
import types

def export_inputs():
    assert sha(BASE/'encode.py')==read(BASE/'encoder.json')['code']
    # Redirect the destination of the original, verified export function only.
    env=dict(vars(encode))
    env['part']=lambda k,sp:OUT/'heldout_inputs.pt'
    f=types.FunctionType(encode.export.__wrapped__.__code__,env)
    with torch.no_grad():report=f(encode.model(),3,'test')
    save('heldout_export.json',report)
    print('heldout export',report,flush=True)

if __name__=='__main__':
    setup()
    name=sys.argv[1] if len(sys.argv)>1 else '2'
    selected=read(OUT/('selection'+name+'.json'))
    assert sha(OUT/(selected['selected']+'_best.pt'))==selected['sha']
    if not (OUT/'heldout_export.json').exists():export_inputs()
    assert sha(OUT/'heldout_inputs.pt')==read(OUT/'heldout_export.json')['sha256']
    net=decoder()
    if not (OUT/'test_latent.json').exists():build(net,state_layers(),'test')
    b=Bank('test',net.policy_head)
    result={'baseline':evaluate(net.policy_head,b),'selected':selected['selected']}
    for run in selected['all']:
        path=OUT/(run['variant']+'_best.pt')
        assert sha(path)==run['sha']
        head=copy.deepcopy(net.policy_head)
        head.load_state_dict(load(path)['model'])
        result[run['variant']]=evaluate(head,b)
    result['selection_sha']=sha(OUT/('selection'+name+'.json'))
    assert unchanged()
    save('heldout.json',result)
    print('heldout complete',flush=True)
