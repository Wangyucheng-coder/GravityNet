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

s=load("ripple.json")
w=s["rows"][-1]["sample"][0]
v=s['ref_sample'][0]
new('clockwave',486,158)
box(0,1,486,155,bg)
legend(54,139,"独立参照",blue)
dot(284,139,2.4,red)
txt(295,136,"原始方环（每八点抽取一处）",9,"CN",red)
X,Y=axis(52,36,398,82,0,16,[(i,t) for i,t in zip((0,4,8,12,16),('0','0.5','1','1.5','2'))],
         [(i-1.45,"%.2f"%i) for i in (1.5,1.6,1.7,1.8)],.35)
path([(X(i),Y(r-1.45)) for i,r in enumerate(v+v[:1])],blue,1.55)
for i,r in enumerate(w+w[:1]):
    dot(X(i),Y(r-1.45),2.3,red)
    dot(X(i),Y(r-1.45),.9,white)
txt(250,4,"周期位置 z / π",9,"CN",dim,"mid")
c.save()
rows=load("slicing2.json")["rows"]
lineplot("levels",[[r[k] for r in rows] for k in ("slice_change","max_error","wrong_error")],
         ["两时距之间","正确公式对参照","旧公式对参照"],
         [r['n'] for r in rows],-6,-1,"周期方向网格点数")
