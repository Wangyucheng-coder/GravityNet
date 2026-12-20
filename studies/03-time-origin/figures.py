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


new("overview",486,111)
for j,(title,a,b) in enumerate([
        ("交换选择基态","两两交换惩罚","得到反对称态"),
        ("读取路径","分开记录旧、新端点","保留相关概率"),
        ("测量能谱","自由能级和结合能","检验同一倍率")]):
    x=166*j
    box(x,3,154,104,mint if j==1 else bg)
    txt(x+13,87,"0"+str(j+1),9.7,"EB",sea)
    txt(x+13,64,title,12,"CB",ink)
    txt(x+13,39,a,10,"CN",dim)
    txt(x+13,21,b,10,"CN",dim)
for x in (156,322):
    path([(x,49),(x+6,55),(x,61)],sea,1.5)
c.save()

new("path",486,113)
for i,(title,desc) in enumerate([("探针未配对","保持正号"),("探针连接旧端点","给出负号"),("沿旧边再走一步","恢复正号")]):
    x=166*i
    bgc=peach if i==1 else bg
    box(x,4,154,105,bgc)
    txt(x+11,88,title,10.2,"CB",ink)
    txt(x+143,88,["0","1","2"][i],9.5,"EB",dim,"right")
    if i>=1:path([(x+24,58),(x+77,58)],sea,2.5)
    if i==2:path([(x+77,58),(x+130,58)],blue,2.4,[4,3])
    for j,s in enumerate("PAB"):
        a=x+24+j*53
        dot(a,58,10,sea if j==0 else blue if j<=i else line)
        txt(a,54.5,s,9,"EB",white if j<=i else dim,"mid")
    txt(x+77,18,desc,10,"CB",red if i==1 else sea,"mid")
c.save()

from math import log10,log2
new("affine",486,191)
box(0,0,486,191,bg)
labels=["全通道","一条臂绕过端点读出"]
X,Y=axis(55,37,393,113,5,15,[(j,str(2**j)) for j in range(5,16,2)],[(r+5,'1e'+str(r)) for r in range(-5,0)],4.2)
data=load('unified.json')['cases']
for i,col in enumerate([sea,red]):
    legend([56,224][i],172,labels[i],col,i==1)
    pts=[(X(log2(r[0])),Y(5+log10(r[3]))) for r in data[i]['rows']]
    path(pts,col,1.9,[4,3] if i==1 else None)
    for a,b in pts:dot(a,b,2.6,col)
txt(253,6,"快速子系统尺度",9,"CN",dim,"mid")
c.save()
