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

from math import atan2,cos,sin
new("edge",486,144)
for j,(title,q) in enumerate([("共同起点",[0,0,0]),("先动上点",[1,0,0]),("先动左点",[0,1,0]),("两者都已动",[1,1,0])]):
    x=122*j
    box(x+1,3,116,138,mint if j in (0,3) else bg)
    txt(x+59,121,title,10.5,"CB",ink,"mid")
    v=[(x+59,98),(x+26,41),(x+92,41)]
    for i,(a,b0) in enumerate(v):
        z,w=v[(i+1)%3];angle=atan2(w-b0,z-a)
        m=a*.41+z*.59;n=b0*.41+w*.59
        color=sea if q[i]>=q[(i+1)%3] else red
        path([(a,b0),(z,w)],color,1.55)
        path([(m-4*cos(angle-.69),n-4*sin(angle-.69)),(m,n),(m-4*cos(angle+.69),n-4*sin(angle+.69))],color,1.5)
        txt((a+z)*.5+[-13,0,13][i],(b0+w)*.5+[0,-16,0][i],str(q[i]-q[(i+1)%3]),9.8,"EB",color,"mid")
    for i,(a,y) in enumerate(v):
        dot(a,y,9.0,ink)
        txt(a,y-3,str(q[i]),9,"EB",white,"mid")
c.save()
a=load('autonomous.json')['order']
lineplot('order',[[r[j] for r in a] for j in (1,2,3)],["正序对完整演化","正序对反序","正序误差上界"],[int(r[0]) for r in a],-4,-1,"同一时长中的巡回次数",(53,197,328))
s=[q for q in load("edgeclock.json")["rows"] if q[1]==0]
lineplot('defects',[[r[j] for r in s] for j in (3,4)],["加权的传播能","局部约束检查能"],[r[0] for r in s],-8,-1,"局部更新的细分次数",(53,224))
