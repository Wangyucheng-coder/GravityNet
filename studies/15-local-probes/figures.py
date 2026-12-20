"""Document artwork. It reads saved data only and never runs the scientific models."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

base=Path(__file__).resolve().parent
out=base/"tmp"/"pdfs"
out.mkdir(exist_ok=True,parents=True)
for n,t in (("CN","msyh.ttc"),("CB","msyhbd.ttc"),("EN","arial.ttf"),("EB","arialbd.ttf")):
    pdfmetrics.registerFont(TTFont(n,str(Path("C:/Windows/Fonts")/t),subfontIndex=0))
ink="#142E42"; dim="#4C6577"; sea="#006D6A"; mint="#DDF1EE"; red="#BB4D2B"; peach="#F9E8E0"
line="#D2E1E4"; bg="#F1F6F7"; blue="#2F6084"; white="#FFFFFF"
def rgb(c): return HexColor(c)
def new(title,w,h):
    global c
    c=canvas.Canvas(str(out/(title+".pdf")),pagesize=(w,h),pageCompression=1,invariant=1)
    c.setTitle(title); c.setLineCap(1); c.setLineJoin(1)
def txt(x,y,s,size=10,font="CN",color=ink,where="left"):
    c.setFillColor(rgb(color));c.setFont(font,size)
    getattr(c,dict(left="drawString",right="drawRightString",mid="drawCentredString")[where])(x,y,s)
def box(x,y,w,h,fc=bg,r=6):
    c.setFillColor(rgb(fc)); c.roundRect(x,y,w,h,r,stroke=0,fill=1)
def dot(x,y,r,fc):
    c.setFillColor(rgb(fc)); c.circle(x,y,r,stroke=0,fill=1)
def path(pts,col=sea,lw=2,dash=None):
    c.setStrokeColor(rgb(col));c.setLineWidth(lw)
    if dash:c.setDash(dash)
    p=c.beginPath();p.moveTo(*pts[0])
    for t in pts[1:]:p.lineTo(*t)
    c.drawPath(p);c.setDash()

def load(file):
    return json.loads((base/"verification"/file).read_text(encoding="utf8"))
def axis(x0,y0,w,h,lo,hi,ticks,yticks,ylim=1.0):
    X=lambda x:x0+(x-lo)/(hi-lo)*w
    Y=lambda y:y0+y*h/ylim
    for v,label in yticks:
        path([(x0,Y(v)),(x0+w,Y(v))],line,.65)
        txt(x0-7,Y(v)-2.7,label,8.4,"EN",dim,"right")
    for v,label in ticks:
        path([(X(v),y0-2.2),(X(v),y0)],dim,.7)
        txt(X(v),y0-14,label,8.6,"EN",dim,"mid")
    return X,Y
def legend(x,y,s,col,dash=False):
    path([(x,y),(x+15,y)],col,1.85,[3,2] if dash else None)
    txt(x+21,y-3,s,9.1,"CN",col)


from math import log10, log2
def lineplot(name,curves,labels,ticks,lo,hi,caption,layout=(52,186,317)):
    new(name,486,181)
    box(0,0,486,181,bg)
    X=lambda i:53+396*i/(len(ticks)-1)
    Y=lambda y:38+106*(log10(y)-lo)/(hi-lo)
    for j in range(lo,hi+1):
        path([(53,Y(10**j)),(449,Y(10**j))],line,.7)
        txt(45,Y(10**j)-3,"1" if j==0 else "1e"+str(j),8.4,"EN",dim,"right")
    for i,x in enumerate(ticks):
        txt(X(i),23,str(x),8.6,"EN",dim,"mid")
    txt(252,6,caption,9,"CN",dim,"mid")
    for i,(data,col) in enumerate(zip(curves,(sea,red,blue))):
        legend(layout[i],164,labels[i],col,i==2)
        pts=[(X(j),Y(z)) for j,z in enumerate(data)]
        path(pts,col,1.8,[4,3] if i==2 else None)
        for x,y in pts:
            dot(x,y,2.6,col)
            if i>0:dot(x,y,1.2,bg)
    c.save()

# Two hand-drawn sections indicating parity and common support.
new('envelope',486,123)
for a0,col,lab in ((0,sea,"参考脉冲"),(248,red,"第一方向")):
    box(a0,0,238,123,bg)
    txt(a0+14,101,lab,10,"CB",col)
    txt(a0+224,101,"偶对称" if not a0 else "奇对称",9,"CN",dim,"right")
    level=27 if not a0 else 60
    path([(a0+16,level),(a0+222,level)],dim,.7)
    path([(a0+119,15),(a0+119,90)],line,1,[2,3])
    txt(a0+20,8,"-0.5",8,"EN",dim,"mid")
    txt(a0+218,8,"0.5",8,"EN",dim,"mid")
    txt(a0+119,8,"0",8,"EN",dim,"mid")
    c.setStrokeColor(rgb(col));c.setLineWidth(2.15)
    p=c.beginPath();p.moveTo(a0+18,level)
    if not a0:
        p.lineTo(48,27);p.curveTo(97,27,94,86,119,86);p.curveTo(144,86,141,27,190,27);p.lineTo(220,27)
    else:
        p.lineTo(293,60);p.curveTo(330,60,332,30,349,30);p.curveTo(358,30,360,42,367,60)
        p.curveTo(374,78,376,90,385,90);p.curveTo(402,90,404,60,441,60);p.lineTo(468,60)
    c.drawPath(p)
c.save()
new('folded',486,125)
box(0,0,486,125,bg)
txt(14,102,'标记刚转入回程',10,'CB',sea)
txt(472,102,'五个位置同时开启',9,'CN',dim,'right')
path([(120,73),(445,73),(445,35),(120,35)],dim,1)
for j in range(5):
    x=121+j*81
    box(x-18,62,36,22,mint,4)
    txt(x,69,'L',10,'EB',sea,'mid')
    box(x-18,24,36,22,peach if j==4 else white,4)
    txt(x,31,'F' if j==4 else 'R',10,'EB',red if j==4 else dim,'mid')
    if j!=4:
        path([(x+38,76),(x+43,73),(x+38,70)],dim,.9)
        path([(x+43,38),(x+38,35),(x+43,32)],dim,.9)
for y,s in ((70,'去程读开关'),(32,'回程留窗口')):
    txt(15,y,s,9,'CN',ink)
c.save()
r=load('boxes.json')
lineplot('localflow',[[v[6] for v in r[k]] for k in ['opposite','same']],
         ['反号方向','同号对照'],[v[0] for v in r['same']],-6,0,
         "每侧活动点数（按试验顺序）",layout=(61,290))
