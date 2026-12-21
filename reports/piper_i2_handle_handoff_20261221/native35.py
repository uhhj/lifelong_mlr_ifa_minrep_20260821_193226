"""Check application of the same learned readout on the existing JointView handover event."""
from paired_path import *
@torch.inference_mode()
def main():
    init();torch.set_num_threads(1)
    tag=sys.argv[1] if len(sys.argv)>1 else 'both'
    source='pair' if tag=='both' else tag
    u=read(D/(source+'_lock.json'))
    assert station()==u['settings']['station']
    net=chosen(source)
    model=JointView(read(S/'profiles.json')[ID])
    res={}
    with torch.jit.optimized_execution(False):
        for i in (3,0,1,2):
            res[i]=again(model,i,net,tag)
            q=dict(np.load(D/('pair_%d.npz'%i)))
            v=dict(np.load(D/(tag+'_%d.npz'%i)))
            assert np.array_equal(q['candidate'][:,6],v['candidate'][:,6])
            if tag=='motion':
                previous=dict(np.load(D/('both_%d.npz'%i)))
                for name in ('mode','active','score','route','prior'):assert np.array_equal(v[name],previous[name])
                mask=v['mode']=='base'
                assert np.array_equal(v['candidate'][mask],previous['candidate'][mask])
            elif i!=3:assert np.array_equal(q['candidate'],v['candidate'])
            for k in ['base','dt','stamp','q','meas','raw']:assert np.array_equal(q[k],v[k])
    assert station()==u['settings']['station']
    save(tag+'_field',dict(locked=u['sha'],trials=[res[i]for i in range(4)],peak_mib=torch.cuda.max_memory_reserved()//1048576,utc=stamp(),hardware_commands=0))
    print('PASS')
if __name__=='__main__':main()