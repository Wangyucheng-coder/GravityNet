"""Finite Weyl pair, two repetition counts and a deliberately aliased center.
Order: U V U* V* on column vectors. All powers are iterated, not fitted.
"""
from fd import *
def run(d,b,q0,p0):
    h=2*math.pi/d
    beta=.7
    x=h*np.arange(d)
    def omega(q,p):
        v=sum(np.exp((-.5*(x-q+2*math.pi*j)**2+1j*p*(x-q+2*math.pi*j))/h)
              for j in (-1,0,1))
        return v/np.linalg.norm(v)
    v0=omega(q0,p0)
    a=np.exp(-1j*beta*np.sin(x))
    g=np.exp(-1j*beta*b*np.sin(x))
    def gate(v,m):
        return np.fft.ifft(m*np.fft.fft(v))
    def route(v):
        return a*gate(a.conj()*gate(v,g.conj()),g)
    if d==64:
        F=np.exp(-1j*np.outer(x,np.arange(d)))/math.sqrt(d)
        V=F.conj().T@np.diag(g)@F
        U=np.diag(a)
        W=U@V@U.conj().T@V.conj().T
    t=b*math.cos(q0)*math.cos(p0)
    scales=(1.,math.sqrt(2.))
    counts=[round(s/(beta**2*h)) for s in scales]
    v=v0.copy()
    single=float(.25*np.linalg.norm(route(v0)-v0)**2)
    steps=[]
    for k in range(1,max(counts)+1):
        v=route(v)
        if k not in counts:continue
        s=scales[counts.index(k)]
        measured=float(.25*np.linalg.norm(v-v0)**2)
        ideal=math.sin(.5*s*t)**2
        phase=np.exp(-1j*s*t)
        err=float(np.linalg.norm(v-phase*v0))
        unit=abs(float(np.linalg.norm(v))-1.)
        dense=float(np.linalg.norm(np.linalg.matrix_power(W,k)@v0-v)) if d==64 else None
        assert unit<1.e-9 and (dense is None or dense<1.e-9)
        steps.append([k,measured,ideal,err,unit,dense])
    return [d,single,steps]
if __name__=='__main__':
    if Path('echo.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('ECHO',os.getpid(),flush=True)
    series=[]
    for b,q,p in [(1.,0.,0.),(1.,math.pi/2,0.),(1.,.36,-.47),(2*math.pi,0.,0.)]:
        rows=[]
        for n in (64,128,256,512,1024,2048,4096):
            if time.perf_counter()-t0>160:raise TimeoutError()
            rows.append(run(n,b,q,p))
        print('SIGNAL',b,q,'%.7g %.7g'%(rows[-1][2][0][1],rows[-1][2][1][1]),flush=True)
        assert all(rows[-1][2][k][3]<rows[0][2][k][3] for k in range(2))
        series.append(dict(b=b,q=q,p=p,current=b*math.cos(q)*math.cos(p),rows=rows))
    save('echo',dict(beta=.7,scales=[1.,math.sqrt(2.)],series=series,
         columns=['dimension','one_step_energy','two_scales'],
         step_columns=['count','energy','classical_energy','vector_error','norm_error','dense_error']))
