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

new('twopath',486,120)
box(0,0,486,120,bg)
for y,sgn in [(83,'+'),(37,'-')]:
    path([(32,60),(84,y),(170,y),(229,y),(308,y),(380,60)],dim,1.1)
    box(92,y-12,105,24,mint if sgn=='+' else peach,5)
    txt(144,y-3,'同路转移  '+sgn,9.4,'CB',sea if sgn=='+' else red,'mid')
    box(213,y-12,94,24,white,5)
    txt(260,y-3,'先形成乘积',9.2,'CN',ink,'mid')
dot(32,60,4,ink)
txt(32,20,'两份因子',8.7,'CN',dim,'mid')
dot(380,60,4,ink)
txt(428,56,'最后平均',9.2,'CB',sea,'mid')
c.save()
new('tree',486,126)
box(0,0,486,126,bg)
for flip in (0,1):
    X=lambda x:486-x if flip else x
    col=red if flip else sea
    for k in range(3):
        y=26+36*k
        txt(X(34),y-3,('p' if flip else 'k')+str(k+1),10,'EB',col,'mid')
        path([(X(55),y),(X(99),y),(X(135),62)],col,1.2)
        dot(X(55),y,3,col)
    path([(X(135),62),(X(243),62)],ink,1.35)
    dot(X(135),62,4,col)
path([(243,26),(243,95)],red,1,[3,3])
txt(243,107,'切开一条内部线',9.3,'CB',ink,'mid')
txt(243,9,'两侧波数和相反，取叶子数较少的一侧估计',9.3,'CN',dim,'mid')
c.save()
r=load('bracket.json')['cases']
lineplot('threebr',[[abs(v[3][0]) for v in r[k]['rows'][::-1]] for k in (1,2,0)],
         ['两路与逆转角','换回有限角','最近邻与逆转角'],['0.03','0.06','0.12','0.24'],-11,-2,
         '场振幅  ·  两个法向推进括号的绝对差',layout=(54,193,331))
r=load('oblique.json')['cases']
lineplot('gauge',[[v[6] for v in r[k][2:]] for k in ('curved','gauge')]+[[v[8] for v in r['gauge'][2:]]],
         ['有曲率波度规','平直坐标波度规','坐标波末态约束'],
         ['24 / 5 / 16','40 / 7 / 24','64 / 10 / 32','64 / 10 / 64'],-11,-1,
         '每轴点数 / 匹配上限 / 时间步数  ·  最大绝对误差',layout=(49,187,338))
