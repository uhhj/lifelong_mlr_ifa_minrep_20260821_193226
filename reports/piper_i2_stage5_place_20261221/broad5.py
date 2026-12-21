"""FIR coefficients from demonstration joint covariances and broad-band disturbances.
The only optimization inputs are the 50 training references; model choice uses validation."""
from select_response import *
def frequency(w,f,rate):
    return np.exp(-2j*np.pi*np.outer(f,np.arange(len(w)))/rate)@w
def compare(sel,segments):
    w=sel
    err=[];turn=[];aerr=[];gap=[];advance=[]
    for q,t,i in segments:
        y=lfilter(w,[1.],q-q[:1],axis=0)+q[:1]
        start=10
        v=pose(q)
        z=pose(y)
        err.append(np.linalg.norm((z-v)[start:,:3],axis=1))
        aerr.append(np.linalg.norm(np.rad2deg((y-q)[start:]),axis=1))
        direction=v[start:,:3]-v[start-3:-3,:3]
        attempt=z[start:,:3]-v[start-3:-3,:3]
        norm=np.linalg.norm(direction,axis=1)
        good=norm>2
        turn.extend((np.sum(direction[good]*attempt[good],1)<0).tolist())
        advance.extend((np.sum(direction[good]*attempt[good],1)/norm[good]**2).tolist())
    loss=np.percentile(np.concatenate(err),[50,90,95])
    band=np.concatenate([abs(frequency(w,np.linspace(5.,9.,81),fs))for fs in (26,28,30)])
    low=abs(frequency(w,np.linspace(0,2.,31),29))
    amp=np.sqrt(np.mean(band**2))
    horizon=np.mean(w*np.arange(len(w)))*len(w)
    peak=float(abs(frequency(w,np.linspace(0,14.5,300),29)).max())
    score=6*(peak-1)+loss[0]+.48*loss[-1]+6*amp+3.0*(low.max()-1)+.5*horizon+20*np.mean(turn)
    return dict(peak=peak,choice=sel,clean_position_mm=loss,joint_deg_p95=np.percentile(np.concatenate(aerr),95),
     reverse=np.mean(turn),progress=np.median(advance),synthetic_gain=amp,slow_peak=low.max(),
     ramp_lag=horizon,score=score)
def solved(length,sigma,offset,level):
    train=pool[length]
    # Difference operator annihilates constant postures; penalty on accelerations from data.
    t=np.arange(length,dtype=float)
    cov=train.T@train/len(train)
    freqs=np.r_[np.linspace(4.5,10,140),np.linspace(9.5,15.,55)][None,:,None]
    w=np.exp(2j*np.pi*freqs*t[None,None,:]/np.linspace(26.,30.,7)[:,None,None]).reshape(-1,length)
    noise=(w.T@w.conj()/len(w)).real
    eye=np.eye(length)
    mat=cov+sigma**2*(noise+level*eye)
    c=np.stack([np.ones_like(t),t],-1)
    bias=cov[:,0]
    k=np.linalg.solve(np.block([[mat,c],[c.T,np.zeros((2,2))]]),np.r_[bias,1,offset])[:-2]
    return k
def design():
    global pool
    init();state();tra=list(runs('train'));vals=list(runs('val'))
    assert len(set(s[2]for s in tra))==50
    pool={}
    specs=[]
    for n in (5,6,7,8,9,10,11,12,14,16):
        x=np.concatenate([np.lib.stride_tricks.sliding_window_view(s[0],n,axis=0).reshape(-1,n)for s in tra if len(s[0])>=n])
        pool[n]=np.rad2deg(x-x[:,:1])
        for sig in (.08,.18,.35,.7,1.2,2.):
            for lag in (.0,.06,.14,.23):
                for ridge in (.005,.06):
                    w=solved(n,sig,lag,ridge)
                    specs.append(([n,sig,lag,ridge],w))
    # Use the identical score as for the moving average family on the same windows.
    board=[]
    for spec,w in specs:
        d=compare(w,vals)
        board.append(dict(d,spec=spec))
    board.sort(key=lambda d:d['score'])
    winner=board[0]
    emit('val',winner)
    out('broad',dict(candidates=len(board),train_count=50,val_count=8,best=winner,
        trend=board[:8],smoothest=min(board,key=lambda o:o['synthetic_gain'])))
if __name__=='__main__':design()
