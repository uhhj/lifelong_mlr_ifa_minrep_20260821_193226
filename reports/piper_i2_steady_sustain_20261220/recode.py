"""Re-encode the eight measured states under the original frozen language, visual and temporal weights."""
from common_stage import *
from jaw_replay import arr,go
import i2_cube_m3 as cube
from sustain_predictor import signal
sys.path.insert(0,str(REF))
import latent as lat

def lineage():
    assert sha(REF/'latent.py')=='248828e24f4c368f113e3beea095f3bedf09f540b7c95b720042ae61d4a5e520'
    assert sha(REF/'common.py')=='3acfcbd016c69f0c11917ccb9a102270b2c1de22271e4d2e706944bf68c0ab0b'
    assert sha(INC/'adapt.py')=='d8fae43dea3b62bdfbd357c5b651f0e4c5102c5123adec9c5b1e75cfbcc8aae9'
    assert sha(lat.inc.ROOT/'ep009.pt')==load(STEADY)['parent']
    assert sha(INC/'epoch015.pt')==lat.FROZEN
def decoder(p):
    cp=load(p)
    net=lat.inc.Decoder()
    net.load_state_dict(cp['decoder'],strict=True)
    return net.cuda().requires_grad_(False).eval()
class Trunk:
    @torch.no_grad()
    def __init__(self):
        lineage()
        self.st=decoder(STEADY)
        self.meta=load(SUSTAIN)['specialization']
        self.enc,scale,shift=lat.state_layers()
        lang=load(INC/'I2_train.pt')['feature'][0:1,0]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.lang=lang.cuda().float()
            self.gain=(1.+scale(self.lang)).reshape(1,1,-1)
            self.bias=shift(self.lang).reshape(1,1,-1)
        cfg=lat.catalog()['I2-MLR-IFA-E15-Sustain1560-A23-20261220']['cube_m3']
        assert all(sha(WD/cfg['path']/k)==h for k,h in cfg['sha256'].items())
        self.norm=dict(np.load(WD/cfg['path']/'norm.npz'))
    @torch.no_grad()
    def latent(self,q,v,sustain=False):
        obs=go(q).float()
        if sustain:
            obs=obs.clone()
            obs[:,:,6]=signal(obs[:,:,6]*1000.,self.meta['coordinate'],self.meta['scale'])*1000.*.001
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.enc(obs)*self.gain+self.bias
            z=torch.cat((self.lang[:,None,None].expand(len(q),8,1,-1),go(v).view(-1,8,2,512),h[:,:,None]),2)
            return self.st.temporal_transformer(z.flatten(1,2))[:,-4].float()
    def stage(self,prev_feat,history):
        center=self.norm['center'][:26]
        scale=self.norm['scale'][:26]
        raw=prev_feat[:,:26]*scale+center
        goal=raw[:,6:8]*45+raw[:,:2]*[50.,100.]+[220.,40.]
        rows=np.array(history,dtype='f',copy=True)
        rows[:,:,6]*=1000.
        p=pos(rows[:,[0,-1],:6])
        now=cube.feats(p[:,1],p[:,1]-p[:,0],rows,np.zeros((len(p),4)),goal)
        out=prev_feat.copy()
        out[:,:26]=(now-center)/scale
        return out
    @torch.no_grad()
    def rebuild(self,orig,feat,q,vis):
        x=orig.clone()
        f=torch.as_tensor(self.stage(feat.numpy(),q))
        x[:,1536:1542]=f[:,:6]
        x[:,1542:2054]=self.latent(q,vis).cpu()
        x[:,-56:]=torch.as_tensor(q.reshape(-1,56))
        return x,f
class Tokens:
    def __init__(self,b):
        sp=b['sp']
        if sp=='test':
            assert (D/'selected.json').exists()
            p=REF/'heldout_inputs.pt'
            assert sha(p)==read(REF/'heldout_export.json')['sha256']
        else:
            p=INC/('I2_'+sp+'.pt')
            assert sha(p)==read(INC/'export.json')['I2_'+sp]['sha256']
        t=load(p)
        self.ix=t['index'].long()
        self.feat=t['feature'][:,1:3].reshape(-1,1024).contiguous()
        assert np.array_equal(np.unique(b['idx'])[self.ix.numpy()],b['idx'])
        assert torch.allclose(b['x'][0,:,2054:3078],self.feat[self.ix[:,-1]].float())
    def __getitem__(self,idx):return self.feat[self.ix[idx]].float()
def inverse(q,xyz,rot):
    j=lat.jacobian(q)
    w=np.array([1.,1.,1.,115.,115.,115.])
    m=j*w[None,:,None]
    t=np.c_[xyz,rot]*w
    return np.linalg.solve(m.transpose(0,2,1)@m+np.eye(6)*100,m.transpose(0,2,1)@t[...,None])[...,0]
def verify(b,tr,tok):
    a=np.linspace(0,len(b['q'])-1,128,dtype=int)
    x,f=b['x'][0,a],b['stage'][0,a]
    xx,ff=tr.rebuild(x,f,b['q'][a],tok[a])
    err=float((xx-x).abs().max())
    err2=float((ff-f).abs().max())
    print('parity',err,err2,flush=True)
    assert err<.03 and err2<.001
    return [err,err2]
if __name__=='__main__':
    seed()
    audit()
    b=demo('val')
    verify(b,Trunk(),Tokens(b))
    print('PASS')
