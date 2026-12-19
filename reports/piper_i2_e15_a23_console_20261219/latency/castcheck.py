"""Compare CLIP BF16 output for different image batch sizes on the archived preview."""
from collections import Counter
from pathlib import Path
import sys,time,json,hashlib
import numpy as np, torch, cv2
from torch.nn import functional as F
here=Path(__file__).resolve().parent
sys.path[:0]=[str(Path(sys.argv[1]).resolve()),str(here.parent/'i2_e15_a23_console_20261219')]
import runner
from preview_recheck import KEY, rows, pct, sha
@torch.inference_mode()
def main(path):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    frames=[x for x in rows(path.with_suffix('')/'inputs.jsonl') if x['plan']['ready']]
    samples=[]
    for x in frames[::4]:
        pix=[np.stack(np.hsplit(cv2.cvtColor(cv2.imread(str(path.with_suffix('')/r['images']['model'])),cv2.COLOR_BGR2RGB),2)) for r in x['window']]
        samples.append(torch.as_tensor(np.stack(pix).reshape(16,144,192,3).transpose(0,3,1,2).copy(),device='cuda'))
    model=runner.load_policy(runner.PROFILES[KEY])
    print('loaded',flush=True)
    net=model.core.net
    def forward(raw):
        x=raw.float()/255.
        x=F.interpolate(x,size=(128,128),mode='bilinear',align_corners=False,antialias=True)
        x=F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        x=(x-net.mean)/net.std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return net.vision(pixel_values=x).pooler_output
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    for k,n in enumerate([16,2,4,8,16]):
        if k==1:
            for layer in net.vision.modules():
                if isinstance(layer,torch.nn.Linear):layer.bfloat16()
        x=samples[0][:n].clone()
        with torch.cuda.stream(s):
            for _ in range(2):y=forward(x)
        g=torch.cuda.CUDAGraph()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g,stream=s):
            y=forward(x)
        g.replay()
        torch.cuda.synchronize()
        vals=[];dur=[]
        for j,b in enumerate(samples):
            t0=time.perf_counter_ns()
            idx=[(j+i)%16 for i in range(n)] if n!=16 else list(range(n))
            x.copy_(b[idx])
            g.replay()
            vals.append(y.float().cpu().numpy())
            dur.append((time.perf_counter_ns()-t0)/1e6)
        if k==0: base=np.stack(vals)
        cmp=np.stack([base[j,[(j+i)%16 for i in range(n)] if n!=16 else list(range(n))] for j in range(len(samples))])
        delta=np.abs(cmp-np.stack(vals))
        print(n,len(vals),int(np.any(delta!=0,axis=-1).sum()),int((delta!=0).sum()),float(delta.max()),pct(dur),str(y.dtype),flush=True)
        del g,y,x
    print('done',torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':main(Path(sys.argv[2]))
