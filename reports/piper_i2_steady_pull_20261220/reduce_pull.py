"""Reduce motion deltas to episode outcomes. All thresholds are descriptive."""
from basis import *
def metrics(a):
    x,y,z=a[:,:3].T
    def n(v):return int(v.sum())
    def sustain(test):return int((np.diff(np.r_[-1,np.where(~test)[0],len(test)])-1).max())
    ok=(y< -2)&(abs(x)<2)&(abs(z)<2)
    return dict(n=len(a),mean=rnd(a[:,:3].mean(0)),mean_abs=rnd(abs(a[:,:3]).mean(0)),
           down=n(z< -2),up=n(z>2),side=n(abs(x)>2),out=n(y<0),out2=n(y< -2),straight=n(ok),
           peak_x=rnd(abs(x).max()),z_bounds=rnd([z.min(),z.max()]),chain_down=sustain(z< -2),chain_ok=sustain(ok),
           negative_z=rnd(np.maximum(-z,0.).mean()),drag=rnd(np.maximum(-y,0.).mean()))
def load_track(which):
    data=read(D/(which+'_comparison_private.json'))
    y=read(D/(which+'_curves_private.json'))
    return data['profiles'],[np.array(a)for a in y]
def reduce(which):
    profiles,curves=load_track(which)
    def part(ids,name):
        return np.vstack([curves[i][slice(*profiles[i]['windows'][name])]for i in ids])
    indices={'closing':(list(range(5)),'closing'),'gripped':(list(range(5)),'gripped'),
        'early':(list(range(5)),'approach'),'down_pair':([0,1],'middle'),'side_pair':([2,4],'gripped'),
        'open1':([0],'opening50'),'open1_before20':([0],'opening20'),'open4':([3],'opening50'),
        'slip4':([3],'slip'),'m7_gripped':([5],'gripped'),'m7_core':([5],'middle'),
        'm7_wait':([5],'opening50'),'m7_clear':([5],'departing')}
    out={}
    for label,start in [('baseline',1),('candidate',11)]:
        v={}
        for desc,(ids,name)in indices.items():
            g=part(ids,name)
            v[desc]={h:metrics(g[:,start+k:start+k+3])for h,k in [('raw',0),('dispatch',3),('previous',6)]}
            v[desc]['angle_mean']=rnd(g[:,start+9].mean())
        out[label]=v
    save(which+'_summary.json',out)
    return out
if __name__=='__main__':
    group=['selected','follow'] if not sys.argv[1:]else sys.argv[1:]
    for name in group:
        r=reduce(name)
        print(name,r['candidate']['down_pair']['raw'],r['candidate']['gripped']['dispatch'],flush=True)
