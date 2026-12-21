"""Build the private, self-contained viewer from local records. The generated file contains images."""
from audit import *
import base64
keys=[
 [0,298,342,391,431,445,461,485,514,540,597],
 [0,236,324,345,380,400,425,510,648,780,842],
 [0,272,307,357,399,424,440,455,465,470,490,530,657],
 [0,137,173,199,278,330,370,391,393,394],
 [0,125,149,174,482,525,543,577,610,630,650,674,685,720,875],
 [0,210,237,280,323,347,355,360,368,375,405,440,474,527,703]]
def shot(im,quality=84):
    return base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,quality])[1]).decode('ascii')
def capture(i):
    f=Trial(i).inputs()
    drift=f.xyz[:,2]
    col=[f.t,f.w,f.cmd,*f.xyz.T,tilt(f.R),f.current]
    if i<5:col.append(closemargin(f))
    samples=np.stack(col,axis=1).round(3)
    images=[]
    for j in keys[i]:
        pair=f.image(j)
        small=cv2.resize(pair,(832,312),interpolation=cv2.INTER_AREA)
        # Show exactly the wrist image the model used, plus the larger synchronized pair.
        images.append([j,shot(small,86),shot(f.image(j,True)[:,192:],94)])
    return dict(i=i+1,start=bjt(f.wall),samples=samples,frames=images)
def viewer(dest):
    template=Path(__file__).with_name('viewer_template.html').read_text(encoding='utf-8')
    blob=json.dumps([capture(i)for i in range(6)],default=npconv,separators=(',',':'),allow_nan=False)
    assert template.count('__PRIVATE_ARRAY__')==1
    with Path(dest).open('x',encoding='utf-8')as fh:
        fh.write(template.replace('__PRIVATE_ARRAY__',blob))
if __name__=='__main__':viewer(sys.argv[2])
