"""Export private strips for all missing wrist frames that otherwise pass around expert close."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,sys.argv[8])
from train import archived_inputs,read


def run():
    ip=archived_inputs()
    p=Path(sys.argv[9])
    base=read(p/"outcomes.json")["groups"]["archive"]
    frames=read(p/"frames_private.json")["archive"]
    band=read(p/"calibration.json")["fit_counts"]["archive"]
    rows=dict(ip.subjects("archive"))
    for ep,r in base.items():
        if r["residual"]!="wrist_missing":
            continue
        rec=rows[ep]
        t=r["anchor"]
        candidates=[x for x in frames[ep] if x["wrist_missing"] and -8<=x["frame"]-t<=8
                    and x["new_over"] and band["min_mm"]<=x["z_mm"]<=band["max_mm"]]
        tiles=[]
        for x in candidates:
            i=x["frame"]
            raw=ip.rp.imaging(rec,i,"wrist")[218:480,145:568]
            small=cv2.resize(raw,(228,141),interpolation=cv2.INTER_AREA)
            title=f"{ep[9:15]} {i-t:+d}"
            cv2.putText(small,title,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),2,cv2.LINE_AA)
            cv2.putText(small,title,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            tiles.append(small)
        if tiles:
            while len(tiles)%4:
                tiles.append(np.zeros_like(tiles[0]))
            strips=[np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]
            assert cv2.imwrite(str(HERE/f"missing_{ep[9:15]}.jpg"),np.vstack(strips))
        print(ep,len(candidates),flush=True)


if __name__=="__main__":
    run()
