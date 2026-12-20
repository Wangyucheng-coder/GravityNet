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

new('ramp',486,123)
box(0,0,486,123,bg)
txt(13,101,'局部线性时距',10,'CB',sea)
txt(473,101,'原点取零，梯度为一',9,'CN',dim,'right')
path([(21,54),(466,54)],dim,.85)
path([(244,18),(244,89)],line,.85,[2,2])
path([(109,19),(379,89)],sea,1.9)
for j in range(-3,4):
    x=244+43*j;y=54+11.15*j
    path([(x,54),(x,y)],line,1)
    dot(x,54,2.6,dim)
    dot(x,y,3.6,red if j<0 else sea)
txt(110,63,"-3a",8,'EN',dim,'mid')
txt(245,33,'中心',8,'CN',dim,'mid')
txt(373,36,'+3a',8,'EN',dim,'mid')
txt(29,27,'负位移',9,'CB',red)
txt(414,78,'正位移',9,'CB',sea)
c.save()
new('orderloop',486,95)
box(0,0,486,95,bg)
for r,(y,label,seq) in enumerate(((66,'交换次序',('V*','U*','V','U')),(28,'原路返回',('V*','U*','U','V')))):
    txt(12,y-3,label,9.5,'CB',ink)
    path([(85,y),(411,y)],dim,1)
    for j,a in enumerate(seq):
        x=118+81*j
        box(x-20,y-11,40,22,mint if a.startswith("U") else peach,4)
        txt(x,y-3,a,10,'EB',sea if a.startswith("U") else red,'mid')
        if j!=3:path([(x+36,y+3),(x+41,y),(x+36,y-3)],dim,1)
    txt(445,y-4,'W' if not r else 'I',11,'EB',ink,'mid')
txt(236,4,'左至右按实际执行顺序，星号表示伴随',8.2,'CN',dim,'mid')
c.save()
rows=load('bond.json')['data'][0]['sectors'][0]['rows']
lineplot('bonds',[[v[i] for v in rows] for i in (3,6,5)],
         ['完整反号误差','仅轴向最近邻','逐边先取绝对值'],[v[0] for v in rows],-6,-1,
         "每周期格距数（按试验顺序）",layout=(53,192,330))
rows=load('echo.json')['series'][3]['rows']
lineplot('alias',[[v[2][j][1] for v in rows] for j in range(2)],
         ['第一种累计时长','第二种累计时长'],[v[0] for v in rows],-5,0,
         "每个量子对的档数（每步加倍）",layout=(72,275))
