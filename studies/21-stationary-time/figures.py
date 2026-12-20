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

new('clocks',486,123)
box(0,0,486,123,bg)
for j,(name,tags,col,isopen) in enumerate((
      ('辅助进度',['0','1','2','3','4'],dim,False),
      ('几何占据',['0','1','2','3','4'],sea,True),
      ('物质读数',['0','1','2','3','4'],red,True))):
    y=96-j*35
    txt(14,y-3,name,9.8,'CB',col)
    path([(118,y),(390,y)],col,1.3)
    for i,z in enumerate(tags):
        x=118+68*i
        dot(x,y,9,col)
        txt(x,y-3,z,8.5,'EB',white,'mid')
    txt(469,y-3,'静止' if not isopen else '相互关联',9.2,'CN',col,'right')
path([(390,51),(390,36)],red,1.3,[3,2])
c.save()
new('size',486,105)
box(0,0,486,105,bg)
for x,s,name,col in ((75,'1,048,576','理论全空间',ink),(242,'65,536','稀疏边算符',sea),(410,'144','直接求低谱',red)):
    box(x-63,15,126,75,white,5)
    txt(x,57,s,16,'EB',col,'mid');txt(x,31,name,9.6,'CB',col,'mid')
for x in (140,308):
    path([(x,50),(x+33,50)],dim,1.2)
    path([(x+29,53),(x+33,50),(x+29,47)],dim,1.2)
c.save()
r=load('endgap.json')['rows']
new('endpoints',486,155)
box(0,0,486,155,bg)
X,Y=axis(54,32,396,88,0,256,[(j,str(j)) for j in (0,64,128,192,256)],[(z,str(z-300)) for z in (0,100,200,300)],300)
for i,(f,col,label) in enumerate(((lambda z:z[5],red,'小端的概率对数'),(lambda z:log10(z[6]),sea,'大端的概率对数'))):
    legend(65+212*i,139,label,col)
    pts=[(X(z[0]),Y(f(z)+300)) for z in r]
    path(pts,col,1.7)
    for x,y in pts:dot(x,y,1.7,col)
txt(247,3,'每条链上的可变闭环数',8.8,'CN',dim,'mid')
c.save()
r=load('relfilter.json')['samples']
lineplot('smoothcost',[[v[i] for v in r] for i in (4,2)],
         ['平滑关联','严格对角关联'],[v[0] for v in r],3,8,
         '可变闭环数（每次加倍） · 纵轴为标量的梯度代价',layout=(80,261))
r=next(z for z in load('timelike.json')['rows'] if z['samples'])
new('orientation',486,157)
box(0,0,486,157,bg)
X,Y=axis(50,33,396,88,0,47,[(v,str(v)) for v in (0,12,24,36,47)],
         [(0,'-0.5'),(.5,'0'),(1,'0.5')],1.)
for i,(values,col) in enumerate(zip(r['samples'],(sea,red))):
    legend(74+216*i,139,'正频支' if i==0 else '负频支',col,i==1)
    pts=[(X(k),Y(v+.5)) for k,v in enumerate(values)]
    path(pts,col,1.65,[3,2] if i==1 else None)
    for x,y in pts[::3]:dot(x,y,1.9,col)
txt(250,4,'第 24 档算例的 48 个物质读数  ·  纵轴为条件期望',8.7,'CN',dim,'mid')
c.save()
