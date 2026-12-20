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


new("pressure",486,151)
box(0,0,486,151,bg)
X,Y=axis(48,32,404,91,0,10.8,[(i,str(i)) for i in (0,2,4,6,8,10)],[(x+.2,str(x)) for x in (-.2,0,.2,.4,.6)],.8)
path([(48,Y(.2)),(452,Y(.2))],dim,.85)
for i,d in enumerate(load("soliton.json")["radial"]):
    col=(sea,blue,red)[i]
    legend(50+147*i,139,"内部频率  "+str(d["w"]),col)
    pts=[(X(r),Y(y+.2)) for r,_,_,y in d['fine']['profile'] if r<10.81]
    path(pts,col,1.55)
    for x,y in pts:dot(x,y,1.9,col)
txt(250,4,"半径",8.8,"CN",dim,"mid")
c.save()
new("travel",486,167)
box(0,0,486,167,bg)
X,Y=axis(45,34,405,100,0,10,[(i,str(i)) for i in range(0,11,2)],[(x+1.5,str(x)) for x in (-1.5,-1.,-.5,0)],1.5)
d=load('fall.json')['groups']
legend(43,152,'共同参照',sea)
legend(165,152,'漏耦合  0.6',red,True)
legend(309,152,'漏耦合  0.8',blue,True)
path([(X(t),Y(x+1.5)) for t,_,x in [[0,0,0]]+d[0]['travel']],sea,1.9)
for j,dd in enumerate(d):
    col=(red,blue)[j]
    path([(X(t),Y(x+1.5)) for t,x,_ in [[0,0,0]]+dd['wrong']],col,1.8,[3,2])
    for t,x,_ in dd['wrong']: dot(X(t),Y(x+1.5),1.9,col)
    for t,x,_ in dd['travel']:dot(X(t),Y(x+1.5),3.2-1.7*j,sea if not j else white)
txt(249,5,"坐标时间",9,"CN",dim,"mid")
c.save()
