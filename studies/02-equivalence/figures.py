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
def graph(pts,x,y,color,dash=False,fill=False):
    data=[(x(t),y(v)) for t,v in pts]
    if fill:
        p=c.beginPath(); p.moveTo(data[0][0],y(0))
        for a,b in data:p.lineTo(a,b)
        p.lineTo(data[-1][0],y(0));p.close()
        c.setFillColor(rgb(mint)); c.drawPath(p,stroke=0,fill=1)
    path(data,color,2,[4,3] if dash else None)
def tablekey(x,y,txt0,txt1,txt2):
    txt(x,y,txt0,9,"CN",dim);txt(x,y-21,txt1,16,"EB",ink);txt(x,y-38,txt2,8.8,"CN",dim)
disp=load("dispersion.json")
mass=load("mass.json")
eq=load("equivalence.json")
clock=load("clock.json")
new('cover-results',486,158)
box(0,0,486,158,bg,8)
txt(15,135,'复合体的归一化引力系数',10.3,"CB")
txt(472,135,'四类内部结构',9,'CN',dim,'right')
legend(146,109,'固定坐标长度',red)
legend(258,109,'固定固有尺度',sea)
x0=86
for i,k in enumerate(eq["finite"]["comparisons"]):
    y=86-i*21
    txt(15,y-3,"构型 "+chr(65+i),9.3,'CN',dim)
    path([(x0,y),(451,y)],line,.7)
    a=x0+340*k['fixed'];b0=x0+340*k['proper']
    path([(a,y),(b0,y)],"#9BBABA",1.4)
    dot(a,y,4,red);dot(b0,y,4,sea)
    txt(a-9,y-3,"%.3f"%k['fixed'],9,"EB",red,"right")
    txt(b0+10,y-3,"1",9,"EB",sea)
path([(x0,15),(x0,94)],line,.75)
txt(86,5,"0",8,"EN",dim,"mid")
c.showPage();c.save()

new("spectrum",486,159)
box(0,0,486,159,bg,8)
txt(15,136,"同一个静能，哪些部分参与引力？",10.6,"CB")
legend(271,139,"边界项",blue)
legend(350,139,"重连项",red)
txt(15,112,"截断  /  配对权  /  强度",8,"CN",dim)
txt(470,112,"静能",8,"CN",dim,"right")
for i,r in enumerate(clock['spectra']):
    y=92-i*19
    txt(16,y-3,str(r["R"])+"  /  "+str(r["alpha"])+"  /  "+str(r["strength"]),9,"EN",dim)
    a=116; b0=a+382*r['boundary']; e=a+382*r['rest']
    box(a,y-4,b0-a,8,blue,0); box(b0,y-4,e-b0,8,red,0)
    txt(470,y-3,'%.4f'%r['rest'],9.5,'EB',ink,'right')
c.showPage();c.save()

new('a4-fit',486,211)
box(0,0,486,211,bg,8)
txt(15,190,"四次色散系数的合并相对似然",11,"CB")
txt(470,190,"83 个事件",9.1,"CN",dim,"right")
x,y=axis(39,42,415,121,-1200,900,[(i,str(i)) for i in (-1200,-800,-400,0,400,800)],[(0,"0"),(.5,"0.5"),(1,"1")],1.06)
ps=disp["chart_A4_relative_likelihood"]
graph(ps,x,y,sea,False,True)
path([(x(0),y(0)),(x(0),163)],red,1.2,[3,2])
dot(x(0),y(.5991984),3.4,red)
txt(x(0)+6,162,"无四次色散",8.8,"CB",red)
lo,_,hi=disp['all'][:3]
path([(x(lo),174),(x(hi),174)],ink,1.1)
for t in [lo,hi]:
    path([(x(t),170),(x(t),177)],ink,1.1)
txt(x(lo)-6,171,"−620.55",8.1,"CB",ink,"right")
txt(x(hi)+6,171,"187.18",8.1,"CB",ink)
txt(217,180,"90% 等尾区间",8.0,"CN",ink,"mid")
txt(222,8,"A",9.5,"EN",dim);txt(229,6,"4",6.6,"EN",dim);txt(236,8,"(eV",9.5,"EN",dim);txt(250,11,"-2",6.6,"EN",dim);txt(257,8,")",9.5,"EN",dim)
c.showPage();c.save()

new('mass-fit',486,186)
box(0,0,486,186,bg,8)
txt(14,165,"引力子质量的两种采样路线",10.7,"CB")
legend(261,167,"由 A0 变换",sea)
legend(371,167,"直接采样",blue,True)
x,y=axis(39,42,415,102,0,4,[(i,str(i)) for i in range(5)],[(0,"0"),(.5,"0.5"),(1,"1")],1.05)
chart=mass['chart'][1:]
graph([(r[0],r[1]) for r in chart],x,y,sea,False,True)
graph([(r[0],r[2]) for r in chart],x,y,blue,True)
for j,(v,co) in enumerate([(mass["A0_mass_prior"]["primary"][1],sea),(mass["direct_mg_prior"]["primary"][1],blue)]):
    path([(x(v),y(0)),(x(v),y(1))],co,.85,[2,2]);txt(x(v),y(1)+6,"%.3f"%v,8.3,"EB",co,"mid")
txt(192,8,"静质量  /  10",9,"CN",dim);txt(243,11,"-23",6.5,"EN",dim);txt(257,8,"eV / c²",9,"EN",dim)
c.showPage();c.save()
