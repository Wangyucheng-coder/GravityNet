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

def segment(a,b,col):
    from math import atan2,sin,cos
    path([a,b],col,2.3)
    x=(a[0]+b[0])/2;y=(a[1]+b[1])/2
    t=atan2(b[1]-a[1],b[0]-a[0])
    path([(x-4*cos(t-.8),y-4*sin(t-.8)),(x+1.5*cos(t),y+1.5*sin(t)),(x-4*cos(t+.8),y-4*sin(t+.8))],col,1.6)
new('turn',486,133)
for j,(title,explain) in enumerate([("分别读取两个位置","反号关联"),("重复读取同一位置","同号对照")]):
    x=245*j
    box(x,3,241,127,bg if j==0 else peach)
    txt(x+14,108,title,11.3,"CB",ink)
    v=[(x+20,20),(x+102,20),(x+102,83),(x+20,83)]
    color=blue if j==0 else sea
    for i in range(4):
        segment(v[i],v[(i+1)%4],sea if i%2==0 else color)
        dot(*v[i],3.4,ink)
    txt(x+61,64,"s = +1",10.3,"EB",sea,"mid")
    txt(x+61,36,"t = -1" if j==0 else "t = +1",10.3,"EB",color,"mid")
    txt(x+122,68,explain,11.2,"CB",sea if j==0 else red)
    txt(x+122,46,"几何和物质同向" if j==0 else "几何和物质反向",10,"CN",dim)
    txt(x+122,25,"横向波稳定" if j==0 else "横向波不稳定",9.4,"CN",dim)
c.save()
s=load('plaquette.json')
z=s['integrated']
lineplot("brackets",[[r[i] for r in z] for i in (5,6,7)],
        ["反号与目标和","同号与目标和","同号与反向几何"],
        [r[0] for r in z],-4,-1,"每个空间方向的网格点数（按试验顺序）")
z=s['two']['rows']
lineplot("shear",[[r[i] for r in z] for i in (1,2)]+[[s['two']['finest']['fixed_error'] for r in z]],
         ["反号方环","同号方环","冻结几何"],
         [r[0] for r in z],-6,-1,"格距逐次减半")
z=load("packets.json")["wave"]
lineplot("wavepacket",[[r[i] for r in z] for i in (2,3)],
        ["反号方环","同号方环"],[r[0] for r in z],-2,1,"每个通量坐标的档数")
