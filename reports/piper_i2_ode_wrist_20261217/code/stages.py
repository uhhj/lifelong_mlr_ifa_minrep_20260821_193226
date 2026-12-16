"""I2 extension of J stage and intent supervision for two grasps and the closing push."""
import numpy as np
INTENTS=('OPEN','CLOSE','HOLD','RELEASE')
STAGES=('approach','align','grasp','move','finish')
SHARES=np.array([15,30,25,20,10])
def label_episodes(ds,audit,geom):
    marks={e['episode']:e['visual_phase_rows'] for e in audit}
    jaw=np.zeros(len(ds.state),np.int64)
    stage=np.zeros_like(jaw)
    rec=[]
    for ep in ds.metadata['episodes']:
        a,b=ep['start'],ep['stop']
        offset=a-ep['source_rows_inclusive'][0]
        (c,r,_),(c2,r2,_),(push,_,_)=marks[ep['episode_id']]
        c,r,c2,r2,push=[int(i+offset) for i in (c,r,c2,r2,push)]
        assert a<c<r<c2<r2<push<b
        w=ds.state[:,6]
        def mark(u,v,lower,kind):
            # Recover the beginning of the demonstrated closing ramp.
            base=float(np.median(ds.command[max(lower,u-19):max(lower+1,u-11),6]))
            t=u
            while t>max(lower,u-13) and ds.command[t-1,6]<base-2:
                t-=1
            opened=np.percentile(w[max(lower,t-12):u+1],85)
            held=np.median(w[(u+v)//2:v-4])
            target=held+.20*max(0.,opened-held)
            ok=w[t:v]<=target
            hit=np.where(ok[:-1]&ok[1:]&~ds.gap[t:v-1])[0]
            settle=t+(int(hit[0]) if len(hit) else int(np.argmin(w[t:v])))
            hold=min(v-1,max(t+1,settle))
            z=geom.fk(ds.state[hold:v,:6].astype(float))[0]
            distance=np.linalg.norm(z-z[0],axis=1)
            def cross(d):
                hits=np.where(distance>=d)[0]
                return hold+int(hits[0]) if len(hits) else v
            move,far=cross(10.),cross(50.)
            jaw[t:hold]=1
            jaw[hold:v]=2
            jaw[v:min(b,v+12)]=3
            stage[max(t-30,lower):t]=1
            stage[t:move]=2
            stage[move:v]=3
            stage[v:min(b,v+12)]=4
            return [t,hold,move,far,v]
        f=mark(c,r,a,'handle')
        g=mark(c2,r2,r+12,'block')
        # The third squeeze precedes pushing the closed fingers against the front.
        hold3=min(push+12,b)
        jaw[push:hold3]=1
        jaw[hold3:b]=2
        stage[push:b]=4
        rec.append(dict(start=a,stop=b,rank=ep['reverse_rank'],split=ep['split'],
                   close=f[0],hold=f[1],pull10=f[2],pull50=f[3],release=r,second=g,push=push))
    return jaw,stage,rec

def quota(epoch):
    # Largest remainders, apportioned cumulatively to keep the budget exact.
    def cumulative(k):
        scaled = 10243 * k * SHARES
        count = scaled // 100
        extra = int(10243 * k - count.sum())
        count[np.argsort(-(scaled % 100), kind="stable")[:extra]] += 1
        return count

    return cumulative(epoch) - cumulative(epoch - 1)


def balanced_plans(ds, epoch):
    rng = np.random.default_rng(13000 + 42 + epoch)
    # Retain two real prefix anchors in each full optimizer batch.
    starts = np.concatenate([rng.permutation(list(ds.first)) for _ in range(640 // len(ds.first) + 1)])[
        :640
    ]
    remaining = quota(epoch) - np.bincount(ds.stage[starts], minlength=5)
    assert min(remaining) > 0
    groups = []
    for pool, count in zip(ds.stage_pools, remaining):
        # Shuffle four nearby windows as a unit to reuse images in a microbatch.
        passes = []
        for _ in range((int(count) - 1) // len(pool) + 1):
            shift = int(rng.integers(0, 4))
            ordered = np.roll(pool, shift)
            passes.append(
                np.concatenate(
                    [ordered[4 * i : 4 * i + 4] for i in rng.permutation((len(pool) + 3) // 4)]
                )
            )
        ids = np.concatenate(passes)[:count]
        groups.extend(ids[i : i + 4] for i in range(0, len(ids), 4))
    ordinary = np.concatenate([groups[i] for i in rng.permutation(len(groups))])
    assert len(ordinary) == 9603
    for batch in range(320):
        values = np.r_[starts[2 * batch : 2 * batch + 2], ordinary[30 * batch : 30 * batch + 30]].reshape(
            4, 8
        )
        ordinary_mask = np.ones_like(values, dtype=bool)
        ordinary_mask[0, :2] = False
        yield values, ordinary_mask, np.zeros(4, bool)
    yield ordinary[-3:].reshape(1, 3), np.ones((1, 3), bool), np.zeros(4, bool)
