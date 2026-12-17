"""Document artwork. It reads saved data only and never runs the scientific models."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4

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
def strand(pts,col):
    path(pts,white,6);path(pts,col,3)
    for x,y in (pts[0],pts[-1]):
        dot(x,y,4.2,white);dot(x,y,3.1,col)
new("strings",486,194)
# A schematic section of a cubic network. Fixed artwork only.
box(0,0,486,194,bg,9)
for off,title in ((0,"端点各自通向边界"),(244,"两个端点彼此配对")):
    txt(off+15,171,title,11,"CB")
    for x in range(22,228,16):
        for y in range(48,161,16):dot(x+off,y,1.12,"#B4CED3")
    path([(off+22,48),(off+22,160),(off+214,160),(off+214,48),(off+22,48)],"#9EB8C0",.85,[2,3])
    for x0 in [off+70,off+166]:
        dot(x0,112,14,white);dot(x0,112,11.5,ink)
    strand([(off+70,123),(off+70,144),(off+54,144),(off+54,160)],sea)
    strand([(off+166,101),(off+166,80),(off+182,80),(off+182,48)],sea)
    if off==0:
        strand([(81,112),(102,112),(102,96),(86,96),(86,80),(54,80),(54,64),(22,64)],sea)
        strand([(155,112),(134,112),(134,128),(150,128),(150,144),(182,144),(182,128),(214,128)],sea)
    else:
        strand([(off+81,112),(off+102,112),(off+102,96),(off+134,96),(off+134,128),(off+150,128),(off+150,112),(off+155,112)],red)
    txt(off+118,21,"4 个端点通向外边界" if not off else "2 个端点通向外边界",10,"CB",sea,"mid")
path([(241,18),(241,177)],"#CEDFE2",.8)
c.showPage(); c.save()

new("source",486,160)
# A schematic probe insertion and the two boundary-flux outcomes.
box(0,0,486,160,bg,9)
dot(60,77,25,ink);txt(60,73,"M",13,"EB",white,"mid")
path([(65,102),(65,123),(94,123),(94,144)],sea,2)
dot(94,144,3.8,sea)
dot(139,77,7,red);txt(139,53,"探针",9,"CB",red,"mid")
path([(87,77),(129,77)],dim,1,[2,3]);txt(108,84,"r",10,"EN",dim,"mid")
path([(149,77),(176,77),(176,118),(204,118)],sea,1.6)
path([(176,77),(176,40),(204,40)],red,1.6)
for top,colour,tag,caption,sign in [(118,sea,"探针的弦到达边界","原来的开放弦保留","+1"),(40,red,"探针与原有端点配对","原来的一条开放弦消失","−1")]:
    dot(204,top,3,colour)
    txt(219,top+4,tag,10.5,"CB",colour)
    txt(219,top-13,caption,9,"CN",dim)
    txt(438,top-6,sign,18,"CB",colour,"mid")
txt(438,141,"边界计数变化",8.4,"CN",dim,"mid")
c.showPage();c.save()

def series(pts,color,lw=1.7,dash=None): path(pts,color,lw,dash)
def load(name): return json.loads((base/"verification"/name).read_text(encoding="utf8"))
data=load("wave.json")
new("wave",486,180)
box(0,0,486,180,bg,7)
cases=[v for v in data["cases"] if v["n"]==511]
for off,stage in ((0,0),(240,1)):
    x=off+36; y=31; w=182; h=103
    txt(x,153,"t = 1.5" if not stage else "t = 3",10,"EB",ink)
    for yi,label in [(0,"0"),(.25,"0.25"),(.5,"0.50")]:
        yy=y+h*yi/.55
        path([(x,yy),(x+w,yy)],"#C2D5DA",.75)
        txt(x-5,yy-2.8,label,8,"EN",dim,"right")
    for xi in (-6,-3,0,3,6):
        xx=x+w*(xi+6)/12
        txt(xx,y-13,str(xi),8,"EN",dim,"mid")
        path([(xx,y),(xx,y-2)],dim,.65)
    path([(x+w/2,y),(x+w/2,y+h)],"#C2D5DA",.7,[2,2])
    for rec,col in [(cases[0],blue),(cases[2],red)]:
        line0=rec["samples"][stage]
        pts=[(x+w*(j+24)/48,y+h*line0[abs(j)]/.55) for j in range(-24,25)]
        series(pts,col,1.9,[4,2] if col==blue else None)
    txt(x+w+10,y-13,"z",8,"EN",ink)
    for tag,clr,dx in [("线性",blue,78),("振幅 0.5",red,133)]:
        path([(x+dx-18,156),(x+dx-4,156)],clr,1.7,[4,2] if clr==blue else None)
        txt(x+dx,153,tag,8.6,"CN",clr)
c.showPage();c.save()
d=load("paths.json")["triple"]
new("three",486,139)
box(0,0,486,139,bg,7)
for col,caption,lo,hi,ti,xx in [(1,"边界质量",3.31,3.36,"Minf",0),(3,"探针响应",.608,.616,"lapse",242)]:
    x=xx+44;y=26;w=168;h=79
    txt(x,114,caption,10,"CB")
    for f in [0,.5,1]:
        yy=y+f*h
        txt(x-5,yy-3,f"{lo+f*(hi-lo):.3f}",8.1,"EN",dim,"right")
        path([(x,yy),(x+w,yy)],line,.7)
    py=lambda v:y+h*(v-lo)/(hi-lo)
    path([(x,py(d[ti])),(x+w,py(d[ti]))],red,1.3,[3,2])
    pts=[]
    for i,row in enumerate(d["finite"]):
        xx1=x+w*i/6
        txt(xx1,y-12,str(row[0]),8,"EN",dim,"mid")
        pts.append((xx1,py(row[col])))
    series(pts,sea)
    for pt in pts: dot(*pt,3,sea)
c.showPage();c.save()
new("errors",486,138)
box(0,0,486,138,bg,7)
rc=load("interaction.json")["comparison"]
txt(16,113,"纵向三寄存器   /   第六步绝对误差",10,"CB")
x=43; y=25; w=266; h=74
from math import log10
for k in [0,2,4]:
    yy=y+h*(1-k/5)
    path([(x,yy),(x+w,yy)],line,.75)
    txt(x-7,yy-3,["1","0.01","1e-4"][k//2],8,"EN",dim,"right")
for q,v in enumerate(rc): txt(x+q*w/3,y-11,str(v[0]),8,"EN",dim,"mid")
for i,cl,label in [(1,red,"原更新"),(2,blue,"修正约束项"),(3,sea,"同时匹配初态")]:
    pts=[(x+j*w/3,y+h*(1+log10(r[i])/5)) for j,r in enumerate(rc)]
    path(pts,cl,1.8)
    for pt in pts:dot(*pt,2.8,cl)
    path([(344,110-20*i),(362,110-20*i)],cl,2)
    txt(369,107-20*i,label,9,"CN",cl)
txt(410,16,"横轴为每个寄存器的维数",8,"CN",dim,"mid")
c.showPage();c.save()
