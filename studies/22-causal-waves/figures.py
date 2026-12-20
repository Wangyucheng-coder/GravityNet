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
    for j in range(lo,hi+1,2):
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

new('cone',486,152)
box(0,0,486,152,bg)
a=(188,22);d=(188,130);b=(272,76);c0=(104,76)
for label,seq,col in [('沿右侧推进',[a,b,d],sea),('沿左侧推进',[a,c0,d],red)]:
    path(seq,col,2.2)
    for x,y in seq:dot(x,y,4,col if y==76 else ink)
path([(188,33),(188,119)],dim,1,[3,3])
for x,y,s in ((188,8,'A'),(290,73,'B'),(87,73,'C'),(188,137,'D')):
    txt(x,y,s,10,'EB',ink,'mid')
txt(23,127,'时间增加',9.5,'CB',ink)
path([(42,48),(42,111)],dim,1);path([(38,106),(42,111),(46,106)],dim,1)
legend(333,97,'右侧两段',sea)
legend(333,68,'左侧两段',red)
txt(382,36,'相同起点与终点',8.8,'CN',dim,'mid')
c.save()
new('cuts',486,153)
box(0,0,486,153,bg)
ys=[0,1,2,1,2,3,2,3,2,1,0]
pt=lambda i,h:(42+i*40,26+25*h)
for h in range(5):
    path([pt(0,h),pt(10,h)],line,.65)
    txt(28,23+25*h,str(h),8,'EN',dim,'right')
path([pt(i,h) for i,h in enumerate(ys)],sea,2)
for i,h in enumerate(ys):dot(*pt(i,h),3,sea)
path([pt(2,2),pt(3,3),pt(4,2)],red,2,[3,2])
dot(*pt(3,3),3,red)
x,y=pt(3,1);path([(x,y+5),(x,y+39)],red,1);path([(x-3,y+35),(x,y+39),(x+3,y+35)],red,1)
txt(x,123,'可翻转的谷点',9.5,'CB',red,'mid')
txt(330,133,'相邻高度只差一步',9.2,'CB',sea,'mid')
txt(241,8,'空间位置  ·  虚线是一次局部推进后的切片',8.8,'CN',dim,'mid')
c.save()
r=load('diamond22.json')['coupled']
lineplot('waveerror',[[v[j] for v in r] for j in (3,5,6)],
         ['第二极化误差','纵向几何误差','同格两路径差'],[v[0] for v in r],-16,0,
         '空间区间数（逐次加倍）',layout=(51,190,327))
