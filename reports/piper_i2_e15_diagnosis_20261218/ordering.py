"""Compare replay event order on image and archived send-start timelines.
Only the original M7 physical write time is observable.
"""
from archived import *

def check():
    validate()
    z=np.load(CHAIN/'field_private.npz')
    meta=read(ROOT/'response.json')['field']
    refs=read(CHAIN/'comparison.json')['chain']
    out=[]
    for i,a,h in get_logs(list(map(Path,sys.argv[1:]))):
        if i<3:continue
        g=goals(refs[i])
        for tag,(c,j,b) in profile(boundaries(z[f'g{i}'])).items():
            r=meta[i][tag]
            t0=a[j]['pika_17_dispatch']['usb_written_ns']
            assert t0 and r['extra_writes']==0
            ft=np.array([x['feedback_ns']['gripper_ns'] for x in a])
            width=z[f'q{i}']
            opening=first_pair(ft[j:b],(width[j:b]-width[j]>=1)&(ft[j:b]>=t0))
            assert opening is not None
            t1=int(ft[j+opening])
            assert rounded((t1-t0)/1e6)==r['one']
            ev=r['chain']
            if not ev['qualifies']:continue
            first=j+ev['first_open']
            assert g[first]==55 and g[first-1]!=55
            def event(k):
                assert a[k]['stamp']<=a[k]['send_started_ns']
                return dict(image=rounded((a[k]['stamp']-t0)/1e6),
                    decision_proxy=rounded((a[k]['send_started_ns']-t0)/1e6),
                    before_rise=rounded((t1-a[k]['send_started_ns'])/1e6))
            info=dict(i=i,tag=tag,first=event(first),rise=r['one'])
            if ev['reversed_at'] is not None:
                n=j+ev['reversed_at']
                assert g[n]!=55 and g[n-1]==55 and n<min(j+45,b)
                info['reverse']=event(n)
                assert ev['ms_from_usb']==info['reverse']['image']
                info['spacing_proxy']=rounded((a[n]['send_started_ns']-a[first]['send_started_ns'])/1e6)
            out.append(info)
    assert len(out)==7
    dump('ordering.json',out)
    print('done')
if __name__=='__main__':check()
