"""Assemble the private event browser. The resulting local HTML contains paired recordings and is excluded from publication."""
from field37 import *
import html
TAGS=[
{0:'起点',145:'夹把手',240:'本轮开口 90%',273:'要求松把手',302:'拾取接管',320:'离开把手',397:'移向木块',495:'抓块前',504:'要求抓块',517:'开始起抬',535:'抬起木块',589:'搬运',620:'抽屉上方',626:'要求松块',640:'仍未张开',650:'目标回到 30',668:'仍夹着',686:'压向边缘',713:'末帧'},
{0:'起点',136:'第一次闭合',307:'松开重试',344:'重抓把手',433:'本轮开口 90%',441:'要求松把手',462:'拾取接管',490:'离开把手',540:'移向木块',618:'抓块前',623:'要求抓块',640:'开始起抬',655:'抬起木块',697:'搬运',710:'抽屉上方',717:'要求松块',726:'仍未张开',733:'目标回到 30',754:'仍夹着',786:'压向边缘',809:'末帧'},
{0:'起点',140:'夹把手',300:'本轮开口 90%',510:'持续等待',560:'要求松把手',561:'拾取接管',600:'再次写出张开',615:'宽度开始增加',630:'已张开',735:'短闭合',737:'再次张开',788:'要求抓块',810:'起抬',855:'搬运',879:'末帧'},
{0:'起点',135:'第一次闭合',189:'松开重试',214:'重抓把手',340:'本轮开口 90%',500:'仍在保持',685:'无松手指令',890:'接近结束'},
{0:'起点',126:'夹把手',202:'本轮开口 90%',210:'要求松把手',235:'张开中',270:'离开把手',337:'移向木块',360:'要求抓块',410:'搬运',460:'抽屉上方',474:'要求松块',485:'等待张开',510:'木块已脱离',527:'为关抽屉闭爪',630:'关抽屉',703:'末帧'}]
TITLE=['第 1 轮','第 2 轮','原版 · 已抓块','原版 · 未交接','M7 · 成功']
NOTES=['松块指令只保留了 0.773 秒。夹指仍夹着木块时，目标已回到 30 mm。此后开度变大，电流仍维持夹持方向。',
       '第一次抓把手后自行重抓。放块时只维持了 0.518 秒的张开指令，夹爪开度没有实质变化，随后带块向抽屉边缘下压。',
       '松把手指令后约 0.04 秒拾取就接管，夹指仍约 9.9 mm。后面成功拿起木块，但到 30 秒都未发出松块指令。',
       '重抓后一直保持闭爪。30 秒结束前未松开把手，未进入抓块阶段。末张为接近结束的存档图。',
       '松块指令后约 0.93 秒实测达到 50 mm，腕图能看到木块离开夹指。之后改为 5 mm 准备关抽屉。']
def data():
    db=images() | private('detail')
    before=prev.images()
    opt=private('optic')
    out=[]
    for k,s in enumerate(both()):
        tags=TAGS[k]; examples=[]
        for j,label in tags.items():
            key=f'{k}_{j}' if k<2 else f'{k-1}_{j}'
            photo=(db if k<2 else before)[key]
            assert cv2.imdecode(np.frombuffer(base64.b64decode(photo),np.uint8),1).shape==(480,1280,3)
            examples.append(dict(j=j,title=label,photo=photo))
        series=np.column_stack([s.t,s.goal,s.w,s.x,s.cam,s.ma]).round(4)
        initial=[626,717,561,340,474][k]
        a,c,o,h,p,l,r=anchors(k,s)
        record=dict(title=TITLE[k],time=s.month,note=NOTES[k],selected=list(tags).index(initial),samples=examples,
            series=series.tolist(),place=[s.t[l],s.t[r]] if l else None)
        if p:
            d=opt[{0:0,1:1,2:2,4:3}[k]]
            sel=np.asarray([r[0]for r in d['rows']])
            v=np.array([r[1]for r in d['rows']])[:,:,0]
            t=s.cam[sel]
            b=np.median(v-np.stack([np.polyval(np.polyfit(t,y,1),t)for y in v.T],axis=1),axis=1)
            idx=(s.t>=s.t[p]-.6)&(s.t<s.t[p]+.4)
            assert list(np.flatnonzero(idx))==sel.tolist()
            record.update(rim=(np.c_[t-s.cam[p],b]).round(4).tolist(),swing=round(float(np.ptp(b)),1))
        out.append(record)
    return out
def build(folder):
    source=Path(__file__).with_name('timeline37.html').read_text(encoding='utf8')
    payload=data()
    output=source.replace('/*DATA37*/',json.dumps(payload,ensure_ascii=False,separators=(',',':')))
    assert '/*DATA37*/'not in output
    dst=folder/'timeline.html'
    dst.write_text(output,encoding='utf8')
    print(len(output),sum(len(x['samples'])for x in payload))
if __name__=='__main__':build(Path(sys.argv[1]))
