"""Private-record matched M7 reference. The two predictors have different first open frames."""
from release5 import *
def verify():
    init()
    b=cached(2)
    a=blended(b,field_data(b),restore())['smoothed']
    result={}
    for name,v in [('new',a),('parent',b['p']),('recorded',b['live'])]:
        z=pose(v[:,:6])-pose(b['q'][:,:6])
        def window(k,j):
            return dict(rms=float(np.sqrt(np.mean(np.sum(z[k:j,:3]**2,1)))),
                dz=float(np.mean(z[k:j,2])),axis_peak=np.max(abs(z[k:j,:3]),0).tolist())
        result[name]=dict(all_wait=window(474,499),same_command=window(478,499),after=window(499,514))
    return result
if __name__=='__main__':print(json.dumps(verify()))
