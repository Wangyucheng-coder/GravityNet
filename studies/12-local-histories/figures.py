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

new("chain",486,129)
box(0,0,486,129,bg)
txt(18,107,"所有位置可独立检查是否前进",11,"CB",ink)
for j,(y,arr) in enumerate(((77,[3,1,0,2,1]),(30,[3,1,1,1,1]))):
    txt(18,y-4,["更新前","更新后"][j],10,"CB",dim)
    for i in range(4):
        x=88+i*65
        path([(x+10,y),(x+55,y)],line,3.3)
    for i,n in enumerate(arr):
        x=88+i*65
        color=blue if i==0 else (sea if i in (2,3) else ink)
        box(x-16,y-12,32,24,color)
        txt(x,y-4,str(n),11,"EB",white,"mid")
    txt(382,y-4,["边差从右传给左","仅两项改变"][j],9,"CN",dim)
path([(270,52),(230,52)],sea,1.7)
path([(235,48),(229,52),(235,56)],sea,1.7)
c.save()
new("scale",486,167)
box(0,0,486,167,bg)
rows=[v for v in load("productcheck.json")['rows'] if v[0]==4]
X,Y=axis(49,36,402,96,0,len(rows)-1,[(i,str(v[1])) for i,v in enumerate(rows)],
         [(x-2.,str(x)) for x in (2.,2.5,3.,3.5)],1.5)
for i,col in enumerate((sea,red)):
    pts=[(X(j),Y((v[6] if i==0 else v[3]*v[5])-2)) for j,v in enumerate(rows)]
    path(pts,col,1.9)
    for x,y in pts:dot(x,y,2.4,col)
    legend(53+185*i,149,["缩放后的实际间距","总进度的缩放 Rayleigh 商"][i],col)
txt(241,6,"根最大读数 L",9,"CN",dim,"mid")
c.save()
w=load("localclock.json")["trial"]
lineplot("cost",[[r[j] for r in w] for j in (3,4,5)],["加权传播能","检查能","中间读数向量差"],[int(r[0]) for r in w],-6,-1,"总历时内的细分数")
