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

new('diamond',486,135)
for i in (0,1):
    u=247*i
    box(u,0,239,135,bg)
    txt(u+12,113,'活动臂  ·  1100' if i==0 else '备用臂  ·  0011',10,'CB',ink)
    for j in (0,1):
        path([(u+31,65),(u+119,99-j*68),(u+207,65)],
             sea if j==i else line,2.9 if j==i else 1.6,None if i==j else [4,4])
    path([(u+31,65),(u+207,65)],red,1.9)
    for x,y in ((31,65),(119,99),(119,31),(207,65)):dot(u+x,y,3.1,ink)
    txt(u+119,70,'固定回边',8.7,'CN',red,'mid')
    for x,y,label in ((69,88,'a'),(171,88,'b'),(69,36,'c'),(171,36,'d')):
        txt(u+x,y,label,9,'EN',dim,'mid')
    txt(u+119,8,'上臂连通' if i==0 else '下臂连通',8.7,'CB',sea,'mid')
c.save()
new('prefix',486,110)
box(0,0,486,110,bg)
for r,y in enumerate((73,30)):
    txt(13,y-3,'重连前' if not r else '重连后',9.4,'CB',ink)
    path([(86,y),(416,y)],line,2)
    for j in range(7):
        x=86+j*54
        c1=sea if j<3+r else dim
        box(x-14,y-12,28,24,(peach if j==3 else (mint if j<3+r else white)),4)
        txt(x,y-3,str(int(j<3+r)),10.3,'EB',c1,'mid')
    txt(465,y-3,'m = '+str(3+r),10,'EN',dim,'right')
path([(248,58),(248,46)],red,1.3);path([(245,49),(248,46),(251,49)],red,1.3)
c.save()
r=load('shape20.json')
lineplot('pulse',[r['tests'][i][1] for i in (0,-1)],['每束 2 份','每束 32 份'],
     [str(x) for x in r['pulses']],-5,-1,'相位脉冲参数（每次减半） · 度规最大元素误差',layout=(72,285))
r=load('guard20.json')['rows']
lineplot('guard',[[v[j][1] for v in r] for j in (2,3,4)],['中心支','反射角支','占据端点'],
       [v[0] for v in r],-8,1,'每轴相对格点数  ·  单个寄存器上的附加能量')
new('blocks',486,99)
box(0,0,486,99,bg)
for a,b,s,col,p in ((11,108,'61,440',ink,'全空间'),(190,104,'720',sea,'联合矩阵'),(363,109,'9',red,'低能谱带')):
    box(a,17,b,65,white,6)
    txt(a+b/2,53,s,17,'EB',col,'mid');txt(a+b/2,30,p,9.4,'CB',col,'mid')
for x,s in [(127,'闭合与对称'),(300,'直接求谱')]:
    path([(x,46),(x+55,46)],dim,1)
    path([(x+51,49),(x+55,46),(x+51,43)],dim,1)
    txt(x+28,55,s,8.1,'CN',dim,'mid')
c.save()
new('trajectory',486,153)
box(0,0,486,153,bg)
r=load('stringcell.json')['trajectory']
for j in (0,1):
    left=50+j*240;w=167
    lo,hi=(-.26,-.06) if not j else (0,.004)
    color=sea if not j else red
    txt(left+80,132,'空间剪切分量' if not j else '振子平均档数',10,'CB',color,'mid')
    X=lambda k:left+k*w/4
    Y=lambda y:27+89*(y-lo)/(hi-lo)
    for k in range(3):
        v=(hi-lo)*k/2+lo
        path([(X(0),Y(v)),(X(4),Y(v))],line,.75)
        txt(X(0)-5,Y(v)-2.6,('%.2f' if not j else '%.3f')%v,8,'EN',dim,'right')
    pts=[(X(i),Y(x[j])) for i,x in enumerate(r)]
    path(pts,color,2)
    for i,(x,y) in enumerate(pts):
        dot(x,y,3,color)
        txt(x,12,str(i),8,'EN',dim,'mid')
c.save()
