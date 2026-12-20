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
    for j in range(lo,hi+1,2 if hi-lo>9 else 1):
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

new('sites',486,136)
box(0,0,486,136,bg)
for i in range(3):
    path([(24+91*i,20),(24+91*i,114)],dim,1)
    path([(24,20+47*i),(206,20+47*i)],dim,1)
for i in range(3):
    for j in range(3):
        x=24+i*91;y=20+j*47
        dot(x,y,3.5,ink)
        if i<2:dot(x+45.5,y,3.3,red)
        if j<2:dot(x,y+23.5,3.3,red)
        if i<2 and j<2:box(x+41.5,y+19.5,8,8,sea,1.5)
for j,(k,s,col) in enumerate((('顶点','标量、能量、对角应力',ink),
                              ('棱心','能流与物理动量',red),('面心','非对角应力',sea))):
    y=109-41*j
    if j<2:dot(252,y+2,3.3,col)
    else:box(248,y-2,8,8,col,1.5)
    txt(266,y-1,k,10,'CB',col)
    txt(266,y-16,s,9.5,'CN',dim)
c.save()
new('collision',486,160)
box(0,0,486,160,bg)
for panel,col in enumerate((sea,red)):
    off=40+243*panel
    txt(off-19,139,'入射波矢' if panel==0 else '出射波矢',10,'CB',col)
    for k in range(3):
        path([(off+62*k,20),(off+62*k,122)],line,.8)
        path([(off,20+51*k),(off+124,20+51*k)],line,.8)
    pt=lambda i,j:(off+62*i,20+51*j)
    r,s=(((0,1),(2,1)) if panel==0 else ((1,0),(1,2)))
    for u in (r,s):
        path([pt(0,0),pt(*u)],col,2)
        dot(*pt(*u),3.5,col)
        path([pt(*u),pt(2,2)],col,1,[3,3])
    dot(*pt(2,2),3.5,ink)
    txt(off+131,118,'(2s, 2s)',9,'EB',ink)
    txt(off+3,7,'0',8,'EN',dim,'mid')
    txt(off+124,7,'2s',8,'EN',dim,'mid')
    txt(off-9,120,'2s',8,'EN',dim,'right')
c.save()
g=load('staticpole.json')['grids']
lineplot('kernel',[[abs(v[1]) for v in z['rows']] for z in g],
         ['最近邻轴向','四阶轴向'],[v[0] for v in g[0]['rows']],-8,-2,
         '距离（以格距为单位） · 纵轴为静态核的相对偏差绝对值',layout=(70,262))
r=load('collide.json')['rows']
lineplot('defect',[[abs(v[1]) for v in data] for data in r],
         ['二阶','四阶','六阶'],[v[0] for v in r[0]],-14,0,
         '每边点数（盒长不变） · 纵轴为动量差绝对值',layout=(67,211,362))
