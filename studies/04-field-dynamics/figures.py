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

from math import log10
def convergence(key,xlabel,labels,series,lo=-7,hi=0):
    new(key,486,213)
    box(0,0,486,213,bg)
    xs=[q[0] for q in series[0]]
    X=lambda x:54+393*(log10(x)-log10(xs[0]))/(log10(xs[-1])-log10(xs[0]))
    Y=lambda y:37+132*(y-lo)/(hi-lo)
    for j in range(lo,hi+1):
        path([(54,Y(j)),(447,Y(j))],line,.7)
        txt(45,Y(j)-3,"1" if j==0 else "1e"+str(j),8.6,"EN",dim,"right")
    for x in xs:
        txt(X(x),22,str(x),8.7,"EN",dim,"mid")
    txt(250,6,xlabel,9,"CN",dim,"mid")
    for i,(data,col) in enumerate(zip(series,(blue,sea,red))):
        legend([54,188,320][i],192,labels[i],col,i==2)
        pts=[(X(x),Y(log10(y))) for x,y in data]
        path(pts,col,1.8,[4,3] if i==2 else None)
        for x,y in pts:
            dot(x,y,2.7,col)
            if i!=1:dot(x,y,1.25,bg)
    c.save()

new("logic",486,118)
for x,num,title,desc,sub,shade in (
    (0,"01","允许的局部初值","一支标量补足能量","与动量流",bg),
    (166,"02","约束传播","中心点消去时距梯度","比较不同二阶导数",mint),
    (332,"03","完整连续方程","动量迹系数固定","得到两支引力自由度",bg)):
    box(x,5,154,108,shade)
    txt(x+13,90,num,10,"EB",sea)
    txt(x+13,66,title,12,"CB",ink)
    txt(x+13,41,desc,10,"CN",dim)
    txt(x+13,24,sub,10,"CN",dim)
for x in (156,322):
    path([(x,54),(x+6,60),(x,66)],sea,1.5)
c.save()
s=load("spatial.json")
convergence("spatial","每个空间方向的网格点数",["二阶差分","四阶差分","错误迹系数  −0.4"],
    [[(w[0],w[i]) for w in s[k]] for k,i in (("stencil2",3),("stencil4",3),("stencil4",4))],-7,-1)
s=load("gowdy.json")
convergence("gowdy","周期方向的网格点数",["二阶差分","四阶差分","冻结纵向背景"],
    [[(w["n"],w[i]) for w in s[k]] for k,i in (("mixed2","ricci"),("mixed4","ricci"),("mixed4","frozen_ricci"))])
