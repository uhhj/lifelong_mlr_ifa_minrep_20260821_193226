"""Substitute aperture in archived observations solely to audit motion sensitivity.
All images and joints stay fixed. The deployed console and all target logic are untouched.
"""
from origin import *
from field import *
from kinetic_input import embed
import field
field.inputs=embed
def summary_mm(u):
    r=indicators(u)
    return {k:r[k]for k in ['n','up','down','out','push','straight','side','mean','peak','avg_distance']}
@torch.inference_mode()
def validate():
    begin()
    lock=result('locked')
    name=lock['choice']
    ctrl=Predict()
    refs=val('aligned_series_private')['profiles']
    sources=[frozen(i)for i in range(6)]
    test={}
    for key,indices,label in [('hold',range(5),'gripped'),('m7',[5],'gripped'),('empty',[3],'slip')]:
        coords=[];images=[];records=[];base=[];post=[]
        for i in indices:
            sl=slice(*refs[i]['windows'][label])
            coords.append(sources[i]['q'][sl])
            images.append(sources[i]['v'][sl])
            records.append(np.array([s['q'][:6]for s in Recorded(i).sent])[sl])
            base.append(cached('aligned',i)['p'][sl,:6])
            post.append(load(DEST/f'{name}_{i}_private.pt')['p'][sl,:6])
        v=torch.cat(images).cuda();q=torch.cat(coords).cuda()
        p=np.vstack(records)
        test[key]={}
        for role,model,ref in [('baseline','aligned',base),('selected',name,post)]:
            ctrl.set(weights(model))
            y,_,_=ctrl.predict(v,q)
            assert abs(y-numpy(torch.cat(ref))).max()<1.e-9
            table={'observed':summary_mm(displacement(p,y))}
            for valmm in [4.,5.,5.5,6.,6.5,7.,7.5,8.,9.,10.,12.,15.]:
                z=q.clone()
                z[:,-1,6]=valmm*.001
                out,_,_=ctrl.predict(v,z)
                table['last_%g'%valmm]=summary_mm(displacement(p,out))
            for d in [-.5,-.25,.25,.5]:
                z=q.clone()
                z[:,:,6]+=d*.001
                out,_,_=ctrl.predict(v,z)
                table['bias_%g'%d]=summary_mm(displacement(p,out))
            test[key][role]=table
            print(key,role,[(mm,r['out'],r['push'])for mm,r in table.items()if mm in ['observed','last_5','last_7','last_9','bias_-0.5','bias_0.5']],flush=True)
    assert verify()
    write(name+'_width',dict(name=name,cases=test,station_ok=True,source=sha(Path(__file__)),at=clock()))
    print('PASS WIDTH')
if __name__=='__main__':validate()
