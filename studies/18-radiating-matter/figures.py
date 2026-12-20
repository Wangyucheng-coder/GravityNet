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

new('support',486,128)
box(0,0,486,128,bg)
for y,s in [(86,'自由波数'),(43,'四次相互作用')]:
    txt(12,y-3,s,9.5,'CB',ink)
box(103,73,209,25,mint,4)
txt(207,82,'与连续波数相同',9.8,'CB',sea,'mid')
box(314,73,156,25,white,4)
txt(392,82,'光滑接回格点规则',9.3,'CN',dim,'mid')
box(103,30,124,25,mint,4)
txt(165,39,'权重等于一',9.8,'CB',sea,'mid')
box(229,30,83,25,peach,4)
txt(270,39,'连续减弱',9.5,'CB',red,'mid')
box(314,30,156,25,white,4)
txt(392,39,'不进入相互作用',9.3,'CN',dim,'mid')
txt(105,10,'0',8.7,'EN',dim,'mid')
txt(228,10,'π / 5',8.7,'CN',dim,'mid')
txt(312,10,'π / 3',8.7,'CN',dim,'mid')
txt(472,110,'单轴无量纲波数的绝对值（示意）',8.8,'CN',dim,'right')
c.save()
new('legs',486,126)
box(0,0,486,126,bg)
for a,b in ((32,93),(32,33),(452,93),(452,33)):
    path([(a,b),(226,63)],sea,1.9)
for x,y in ((118,80),(118,46),(358,80),(358,46)):
    path([(x-6,y+3),(x,y),(x-6,y-3)],sea,1.3)
dot(226,63,4.5,ink)
path([(226,64),(253,112)],red,1.9)
path([(247,109),(253,112),(253,105)],red,1.4)
txt(16,102,'入射能量 3',9.4,'CB',sea)
txt(16,13,'入射能量 3',9.4,'CB',sea)
txt(470,102,'出射能量 2',9.4,'CB',sea,'right')
txt(470,13,'出射能量 2',9.4,'CB',sea,'right')
txt(266,107,'张量波能量 2',9.5,'CB',red)
txt(226,15,'只表示能量流向，空间方向见四动量表',8.5,'CN',dim,'mid')
c.save()
d=load('radiate.json')['runs'][1]['rows']
lineplot('transient',[[v[s] for v in d] for s in (3,4)],
          ['与有限时间解析式的差','与共振系数的差'],[int(v[0]) for v in d],-12,0,
          '终止时间（按试验顺序） · 两个极化的最大复数差',layout=(56,278))
new('channels',486,114)
for i in (0,1):
    left=247*i;box(left,0,239,114,bg)
    txt(left+15,92,'只有一个散射通道' if not i else '两条通道接通三种物质',9.7,'CB',ink)
    for j in range(2):
        if i or j==0:
            x=left+36+j*82;path([(x,57),(x+82,57)],sea,1.9)
    for j in range(3):
        x=left+36+j*82
        col=sea if i or j!=2 else red
        dot(x,57,13,col)
        txt(x,53,'ABC'[j],10,'EB',white,'mid')
    txt(left+119,12,'剩余两个独立倍率' if not i else '只剩一个整体倍率',10,'CB',red if not i else sea,'mid')
c.save()
