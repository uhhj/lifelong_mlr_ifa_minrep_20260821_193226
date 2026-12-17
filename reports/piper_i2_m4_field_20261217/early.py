from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
def early(f):
    t,q,p,x,c,g,a,h=calc(f)
    sent=np.array([r['sent']for r in a])
    sx=fk(sent[:,:6])[0]
    px=fk(p[:,:6])[0]
    data=[]
    for i in [7]:
        data.append([i,field(x[i]),field(px[i]),field(sx[i]),field(np.rad2deg(p[i,:6]-q[0,:6])),field(np.rad2deg(sent[i,:6]-q[0,:6])),field(np.rad2deg(q[i,:6]-q[0,:6]))])
    return data
if __name__=='__main__':print(json.dumps([early(f)for f in files]))