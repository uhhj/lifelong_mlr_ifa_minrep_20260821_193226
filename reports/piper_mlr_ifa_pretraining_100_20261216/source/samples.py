from frozen import *
from torch.utils.data import DataLoader, Dataset, DistributedSampler

def config():
    for name,h in read(ROOT/'upstream_sha.json').items():
        x=(ROOT/name).read_bytes()
        assert hashlib.sha1(('blob %d\0'%len(x)).encode()+x).hexdigest()==h
    def load(s):return yaml.safe_load((ROOT/'upstream'/(s+'.yaml')).read_text())
    c=load('config_pretrain')
    for k,s in [('train','train/default'),('policy','policy/complete_policy'),('data','data/default'),
                ('lifelong','lifelong/multitaskpretraining')]:
        c[k]=load(s)
    c['train']['optimizer']=load('train/optimizer/adam_w')
    for k in ('lr','eps'):
        c['train']['optimizer']['kwargs'][k]=float(c['train']['optimizer']['kwargs'][k])
    c['train']['scheduler']=load('train/scheduler/cosine_annealing')
    c['augmentation']=[load('policy/data_augmentation/'+name)for name in
       ('batch_wise_img_color_jitter_group_aug_tail','affine_aug','erase_aug')]
    assert c['train']['batch_size']==10 and c['train']['n_epochs']==100
    assert c['data']['seq_len']==8 and c['train']['num_workers']==8 and c['train']['use_augmentation']
    c['data']['demo_limit']=50 # pretraining.py overrides data/default.yaml
    c['benchmark_name']='PiPER'
    c['policy']['num_tasks']=3
    c['policy']['use_state']=True
    c['aug']=True
    c['input']=dict(names=NAMES,commands=TASKS,views=['overhead','wrist'],index=sha(ROOT/'index.json'),
        fields=['joints_rad','gripper_mm'],initialization='CLIP ViT-B/16 base only + new rank-8 updates',source=read(ROOT/'upstream_sha.json'),
        steps='linear schedule stepped per optimizer update',validation='no in-training selection or early stop',
        observation='raw joint angles in rad, gripper in metres',action='current command - observation in rad,mm divided by training-set absolute per-axis maximum',readout='last time, first modality (upstream)',
        batch='global batch 10, no accumulation, one GPU',precision='bfloat16 autocast, fp32 mixture and optimizer')
    return c

def seed(n):
    torch.set_num_threads(2)
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
    torch.backends.cuda.matmul.allow_tf32=True

class Sources:
    def __init__(self,resident):
        assert sha(ROOT/'windows.npz')==read(ROOT/'index.json')['index_sha']
        files=np.load(ROOT/'windows.npz',allow_pickle=False)
        self.meta=[];self.im=[];self.records={s:[] for s in SPLITS}
        magnitude=[]
        for k,(name,folder) in enumerate(zip(NAMES,CACHE)):
            q,a,v=[np.load(folder/(s+'.npy')) for s in ('state','command','gripper_valid')]
            q=np.vstack((q,files[name+'_extra']))
            self.meta.append((q,a,v))
            for s in SPLITS:
                win=files[name+'_'+s]
                self.records[s].extend((k,w) for w in win)
                if s=='train':
                    j=win[:,-1];err=np.abs(a[j]-q[j])
                    err[~v[j],-1]=0.
                    magnitude.append(err.max(0))
            images=np.load(folder/'images.npy',mmap_mode='r')
            extra=np.load(folder/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
            if resident:
                buf=np.empty((len(images)+len(extra),2,3,144,192),dtype=np.uint8)
                for im,b in ((images,buf[:len(images)]),(extra,buf[len(images):])):
                    with open(im.filename,'rb',buffering=0) as f:
                        f.seek(im.offset)
                        raw=memoryview(b).cast('B')
                        for i in range(0,len(raw),4<<20):
                            t=raw[i:i+(4<<20)]
                            assert f.readinto(t)==len(t)
                self.im.append((buf,None))
                print('in RAM',name,flush=True)
            else:self.im.append((images,extra))
        self.unit=np.max(magnitude,axis=0)
        assert np.all(self.unit>0) and np.isfinite(self.unit).all()
        assert [len(self.records[s])for s in SPLITS]==[26958,4392,4151]

class Windows(Dataset):
    def __init__(self,ds,split):
        self.ds=ds
        self.rc=ds.records[split]
    def __len__(self):return len(self.rc)
    def __getitem__(self,i):
        k,w=self.rc[i];j=w[-1]
        frames,prefix=self.ds.im[k]
        img=frames[w] if prefix is None else np.stack([frames[l] if l<len(frames) else prefix[l-len(frames)] for l in w])
        q,a,v=self.ds.meta[k]
        state=q[w].copy()
        state[:,6]*=.001
        target=(a[j]-q[j])/self.ds.unit
        if not v[j]:target[6]=0
        return img,state,k,target,v[j],i

def loader(ds,s,cfg):
    data=Windows(ds,s)
    sam=DistributedSampler(data,num_replicas=1,rank=0,shuffle=s=='train')
    g=torch.Generator().manual_seed(cfg['seed'])
    return DataLoader(data,batch_size=cfg['train']['batch_size'],sampler=sam,
        num_workers=cfg['train']['num_workers'],persistent_workers=True,
        prefetch_factor=2,pin_memory=True,generator=g)
