"""PiPER adapter for the public multimodal pretraining configuration."""
from samples import *
from repo_parts import OfficialGPT2Decoder,GMMHead,make_linear_schedule_with_warmup
from torchvision.transforms._functional_tensor import _rgb2hsv,_hsv2rgb

class LowRank(nn.Module):
    def __init__(self,base,r,alpha):
        super().__init__()
        self.base_layer=base
        self.lora_A=nn.Linear(base.in_features,r,bias=False)
        self.lora_B=nn.Linear(r,base.out_features,bias=False)
        nn.init.zeros_(self.lora_B.weight)
        self.scaling=alpha/r
    def forward(self,x):
        return self.base_layer(x)+self.lora_B(self.lora_A(x))*self.scaling

def wrap(model,weights,cfg):
    frozen={k:weights[k] for k in model.state_dict()}
    model.load_state_dict(frozen,strict=True)
    model.requires_grad_(False)
    targets=[(n,m) for n,m in model.named_modules() if isinstance(m,nn.Linear) and n.split('.')[-1] in ('q_proj','v_proj')]
    assert len(targets)==24
    for name,layer in targets:
        parent,key=name.rsplit('.',1)
        setattr(model.get_submodule(parent),key,LowRank(layer,cfg['rank'],cfg['alpha']))
    return set(frozen)

def film(e):
    return nn.Sequential(nn.Linear(e,e),nn.GELU(),nn.Linear(e,e))

def jitter(x,p):
    # Vectorized random factors per RGB frame.
    n=x.size(0);kw=p['network_kwargs']
    def rand():return torch.rand((n,1,1,1),device=x.device)
    def scale(k):return 1.+(rand()*2.-1.)*kw[k]
    keep=rand()>=p['prob']
    y=(x*scale('brightness')).clamp_(0.,1.)
    gray=lambda v:.2989*v[:,0:1]+.587*v[:,1:2]+.114*v[:,2:3]
    m=gray(y).mean((2,3),keepdim=True)
    y=(m+(y-m)*scale('contrast')).clamp_(0.,1.)
    m=gray(y)
    y=(m+(y-m)*scale('saturation')).clamp_(0.,1.)
    hsv=_rgb2hsv(y)
    hsv[:,0:1]=(hsv[:,0:1]+(rand()*2.-1.)*kw['hue'])%1.
    return torch.where(keep,x,_hsv2rgb(hsv))

def augment(x,opts):
    # Sample one affine and one erase box per view, no mixing between views.
    c,a,e=opts
    x=jitter(x,c)
    n,_,h,w=x.size();dev=x.device
    r=torch.rand(2,9,device=dev)
    deg=(r[:,0]*2-1)*math.radians(a['network_kwargs']['degrees'])
    apply=(r[:,1]<a['prob']).float();deg=deg*apply
    t=(r[:,2:4]*2-1)*2*a['network_kwargs']['translate']*apply[:,None]
    theta=torch.stack([deg.cos(),-deg.sin(),t[:,0],deg.sin(),deg.cos(),t[:,1]],1).view(2,2,3)
    grid=F.affine_grid(theta,(2,3,h,w),align_corners=False)
    x=F.grid_sample(x,grid.repeat(n//2,1,1,1),mode='nearest',padding_mode='zeros',align_corners=False)
    s0,s1=e['network_kwargs']['scale'];q0,q1=e['network_kwargs']['ratio']
    area=(s0+(s1-s0)*r[:,4])*h*w
    ratio=q0*torch.exp(r[:,5]*math.log(q1/q0))
    eh,ew=(area*ratio).sqrt().round(),(area/ratio).sqrt().round()
    y0=(r[:,6]*(h-eh+1)).floor();x0=(r[:,7]*(w-ew+1)).floor()
    dy=torch.arange(h,device=dev)[None,:]-y0[:,None]
    dx=torch.arange(w,device=dev)[None,:]-x0[:,None]
    drop=((dy>=0)&(dy<eh[:,None]))[:,:,None]&((dx>=0)&(dx<ew[:,None]))[:,None,:]
    drop=drop&((r[:,8]<e['prob'])&(eh<h)&(ew<w))[:,None,None]
    return x.view(-1,2,3,h,w).masked_fill_(drop[None,:,None],0.).view(n,3,h,w)

class Policy(nn.Module):
    def __init__(self,cfg,checkpoint=True):
        super().__init__()
        self.cfg=cfg
        pc=cfg['policy']
        e=pc['embed_size']
        base=original_clip()
        digest=digest_tensors(base)
        assert digest==read(ROOT/'clip_base_sha256.json')
        self.vision=CLIPVisionModel(CLIPVisionConfig(patch_size=16))
        self.text=CLIPTextModel(CLIPTextConfig())
        self.frozen=wrap(self.vision,base,pc)|wrap(self.text,base,pc)
        assert set(base)-self.frozen<={'text_model.embeddings.position_ids','vision_model.embeddings.position_ids'}
        if checkpoint:self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.image_proj=nn.Linear(768,e)
        self.film_scale=film(e);self.film_shift=film(e)
        self.state_encoder=nn.Sequential(nn.Linear(7,e),nn.ReLU(inplace=True),nn.Linear(e,e))
        self.state_scale=film(e);self.state_shift=film(e)
        self.temporal_transformer=OfficialGPT2Decoder(e,pc['transformer_num_layers'],pc['transformer_num_heads'],
            pc['transformer_dropout'],max_position_embeddings=pc['max_seq_len']*4,train=True)
        self.policy_head=GMMHead(e,7,num_modes=pc['num_gmm_modes'],min_std=1e-4)
        tok=Tokenizer.from_file(str(REF/'clip_tokenizer_goal.json'))
        tokens=[tok.encode(s).ids for s in TASKS]
        assert all(t[0]==49406 and t[-1]==49407 and len(t)<=cfg['data']['max_word_len']for t in tokens)
        self.register_buffer('ids',nn.utils.rnn.pad_sequence([torch.tensor(x) for x in tokens],batch_first=True))
        self.register_buffer('attention', (torch.arange(self.ids.size(1))[None]<torch.tensor(list(map(len,tokens)))[:,None]).long())
        self.register_buffer('mean',torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None])
    def forward(self,rgb,q,k):
        b,t=q.shape[:2]
        x=rgb.flatten(0,2).float()/255.
        x=F.interpolate(x,size=(128,128),mode='bilinear',align_corners=False,antialias=True)
        if self.training and self.cfg['train']['use_augmentation']:
            x=augment(x,self.cfg['augmentation'])
        x=F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        x=(x-self.mean)/self.std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=self.vision(pixel_values=x).pooler_output
            z=self.text(input_ids=self.ids,attention_mask=self.attention).pooler_output[k]
            visual=self.image_proj(v).view(b,t,2,-1)
            visual=visual*(1+self.film_scale(z)[:,None,None])+self.film_shift(z)[:,None,None]
            st=self.state_encoder(q)
            st=st*(1+self.state_scale(z)[:,None])+self.state_shift(z)[:,None]
            tokens=torch.cat([z[:,None,None].expand(-1,t,1,-1),visual,st[:,:,None]],2)
            feat=self.temporal_transformer(tokens.flatten(1,2)).view(b,t,4,-1)[:,-1,0]
        return self.policy_head(feat.float())
    def nll(self,mix,y,m):
        dist=mix.component_distribution.base_dist
        each=dist.log_prob(y[:,None,:])
        lp=each[:,:,:6].sum(2)+torch.where(m[:,None],each[:,:,6],0.)
        return -torch.logsumexp(mix.mixture_distribution.logits+lp,dim=1)
