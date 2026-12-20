"""Finite true-position symbols with exact discrete Hermite nodes.
A spectral factor implements two real correlated sampling paths.
"""
from fd import *
import mpmath as mp
from numpy.polynomial.polynomial import polyval
from functools import lru_cache
mp.mp.dps=150
R=mp.mpf
def mul(a,b):
    c=[R(0)]*(len(a)+len(b)-1)
    for i,u in enumerate(a):
        for j,v in enumerate(b):c[i+j]+=u*v
    return c
def poly(c,x):return mp.polyval(c[::-1],x)
def hermite(t,vals):
    v=[q for q in t for _ in range(2)]
    w=[vals(i)[0] for i in v]
    f=[R(1)];p=[R(0)]*len(v)
    for order,a in enumerate(v):
        for j,u in enumerate(f):p[j]+=u*w[0]
        f=mul(f,[-a,1])
        if not order:
            w=[(vals(x)[1] if x==y else (w[i+1]-w[i])/(y-x))
               for i,(x,y) in enumerate(zip(v,v[1:]))]
        else:w=[(w[j+1]-w[j])/(v[j+order+1]-v[j]) for j in range(len(w)-1)]
    return p
def datum(x,kind):
    if x==0:return R(1),[R(1)/6,R(1)/2,-R(1)/6][kind]
    u=mp.asin(mp.sqrt(x))/mp.sqrt(x)
    v=1/mp.sqrt(1-x)
    du=(v-u)/(2*x)
    return ((u,du),(v,v**3/2),(1/u,-du/u**2))[kind]
@lru_cache(None)
def table(n,b):
    nodes=[mp.sin(mp.pi*j/n)**2 for j in range(b+1)]
    p,a,z=[hermite(nodes,lambda x:datum(x,h)) for h in range(3)]
    u=[R(1)]
    for x in nodes:u=mul(u,[-x,1])
    div=mul(u,u)
    r=mul([-1,1],mul(a,a));r[0]+=1
    L=[R(0)]*(len(r)-len(div)+1)
    for j in range(len(L)-1,-1,-1):
        L[j]=r[j+len(div)-1]
        for h,v in enumerate(div):r[j+h]-=L[j]*v
    err=max(abs(y) for y in r)
    assert err<mp.mpf('1e-65')
    # Divide out the known boundary zeros before selecting spectral roots.
    roots=mp.polyroots(L[::-1],maxsteps=600,extraprec=180)
    G=[R(1)]
    for x in roots:
        h=1-2*x
        w=min((h+mp.sqrt(h*h-1),h-mp.sqrt(h*h-1)),key=abs)
        assert abs(w)<1
        G=mul(G,[-w,1])
    scale=mp.sqrt(poly(L,R(1)))/abs(poly(G,R(-1)))
    assert max(abs(mp.im(y)*scale) for y in G)<mp.mpf('1e-60')
    G=[mp.re(y)*scale for y in G]
    return p,a,z,u,G,err
def symbols(theta,n,b):
    p,h,z,u,g=[np.array(c,dtype=float) for c in table(n,b)[:5]]
    l=theta/2;s=np.sin(l);c=np.cos(l);x=s*s
    A=c*polyval(x,h)
    Q=polyval(x,u)*np.exp(1j*l)*polyval(np.exp(1j*theta),g)
    D=2*s*polyval(x,p)/(2*math.pi/n)
    return D,A,Q,polyval(x,z)*polyval(x,p)
def test(n,b):
    p,h,z,u,g,err=table(n,b)
    nd=vel=act=R(0)
    for j in range(b+1):
        t=2*mp.pi*j/n
        def f(y):return 2*mp.sin(y/2)*poly(p,mp.sin(y/2)**2)
        x=mp.sin(t/2)**2
        nd=max(nd,abs(f(t)-t),abs(mp.cos(t/2)*poly(h,x)-1),
               abs(poly(u,x)),abs(poly(p,x)*poly(z,x)-1))
        vel=max(vel,abs(mp.diff(f,t)-1))
    for j in range(97):
        t=mp.pi*j/96
        x=mp.sin(t/2)**2
        A=mp.cos(t/2)*poly(h,x)
        Q=poly(u,x)*poly(g,mp.exp(1j*t))
        act=max(act,abs(A*A+abs(Q)**2-1))
    assert max(act,vel,nd)<R('1e-60')
    theta=2*math.pi*np.fft.fftfreq(4096)
    d,A,Q,Z=symbols(theta,n,b)
    assert min(A)>-1e-12 and min(Z)>.5
    isom=peak((np.abs(A+Q)**2+np.abs(A-Q)**2)/2-1)
    F=np.fft.ifft(np.exp(-.5j*theta)*(A+Q))
    loc=np.abs(np.fft.fftfreq(len(theta))*len(theta))>3*b+3.1
    beyond=max(peak(F.imag),peak(F.real[loc]))
    assert beyond<1e-11 and isom<1e-10
    assert (d[1:]*theta[1:]>0).all()
    data=[n,b,float(nd),float(vel),float(act),isom,beyond,abs(float(d[2048]))*2*math.pi/n,
          float(A[2048]**2),float(min(Z)),float(err)]
    print('FILTER',n,b,'%.3g %.3g'%(data[4],isom),flush=True)
    return data
if __name__=='__main__':
    if Path('stencil.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('STENCIL',os.getpid(),flush=True)
    rows=[test(n,b) for n,b in ((12,2),(20,4),(24,5),(40,4),(64,6),(96,8),(160,10))]
    save('stencil',dict(rows=rows,columns=['n','band','node','velocity','two_path',
         'grid_isometry','real_support','nyquist','nyquist_average_only','min_PZ','division'],
         precision=mp.mp.dps,mpmath=mp.__version__))
