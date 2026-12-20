"""Smooth, non-finite-range spatial cutoffs. Tests of global momentum and boosts."""
from fd import *
PI=math.pi
def switch(theta,l,h):
    u=(np.abs(theta)-l)/(h-l)
    v=np.clip(u,1.e-7,1-1.e-7)
    f=np.exp(-1/v);g=np.exp(-1/(1-v))
    w=np.where(u<=0,1.,np.where(u>=1,0.,g/(g+f)))
    derivative=-np.sign(theta)*w*(1-w)*(v**-2+(1-v)**-2)/(h-l)
    return w,derivative
def masks(k):
    s,b=switch(k,PI/3,2*PI/3)
    d0=2*np.sin(k/2)
    d=d0+s*(k-d0)
    dd=np.cos(k/2)*(1-s)+s+b*(k-d0)
    return d,d*dd,switch(k,PI/5,PI/3)[0]
def grid(n):
    if time.perf_counter()-t0>150:raise TimeoutError()
    rng=np.random.default_rng(2300+n)
    phi,p,delta=rng.normal(size=(3,n,n,n))
    phi+=.4
    def op(z,F):return np.fft.ifftn(F*np.fft.fftn(z)).real
    def inner(x,y):return float(np.mean(x*y))
    theta=2*PI*np.fft.fftfreq(n)
    d,P,w=masks(theta)
    d2=sum(x**2 for x in np.ix_(d,d,d))
    def check(ell,W):
        W=np.prod(np.broadcast_arrays(*np.ix_(W,W,W)),axis=0)
        z=op(phi,W)
        force=op(z**3/6,W)
        grad=lambda x,i:op(x,1j*np.ix_(ell,ell,ell)[i])
        cost=lambda x:float(np.mean(op(x,W)**4)/24)
        eps=2e-5
        error=abs((cost(phi+eps*delta)-cost(phi-eps*delta))/(2*eps)-inner(force,delta))
        r=[inner(force,grad(phi,i)) for i in range(3)]
        dp=[inner(op(phi,1+d2)+force,grad(phi,i))-inner(p,grad(p,i)) for i in range(3)]
        assert error<1.e-9 and peak(np.subtract(dp,r))<1e-12
        return [peak(np.array(r)),error]
    # Truncation in coordinate space changes the exact dispersion/interaction overlap.
    coeff=np.fft.ifft(w)
    short=np.fft.fft(coeff*(np.abs(np.fft.fftfreq(n)*n)<=4.01)).real
    lines=[check(np.sin(theta),np.ones(n)),check(P,np.ones(n)),check(P,w),check(P,short)]
    assert lines[2][0]<1e-12 and min(lines[i][0] for i in (0,1,3))>1e-14
    return [n,lines,peak((P-theta)*w),float(np.max(abs(w-short)))]
def boost(p,y):
    e=math.sqrt(p*p+1)
    K=np.array([[p,0.,0.],[-p,0.,0.],[0.,p,0.],[0.,-p,0.]])
    t=e*math.cosh(y)+K[:,0]*math.sinh(y)
    K[:,0]=e*math.sinh(y)+K[:,0]*math.cosh(y)
    w,b=switch(K,PI/5,PI/3)
    assert w.min()>0 and peak(K)<PI/3
    A=float(np.prod(w))
    slope=A*float(np.sum(t*b[:,0]/w[:,0]))
    err=peak(np.r_[1.,1.,-1.,-1.]@np.c_[t,K])
    assert err<1e-13
    return [p,y,A,slope,err]
def tail():
    n=16384
    k=2*PI*np.fft.fftfreq(n)
    _,l,w=masks(k)
    return [[R,*[float(np.linalg.norm(np.fft.ifft(q)[R+1:n-R]))
          for q in (w,l)]] for R in (4,8,16,32,64,128,256,512)]
if __name__=='__main__':
    if Path('plateau.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('PLATEAU',os.getpid(),flush=True)
    data=[]
    for n in (20,32,48,64):
        r=grid(n);data.append(r)
        print(n,*['%.4g'%z[0] for z in r[1]],flush=True)
    examples=[]
    for p in (.36,4*PI/15):
        for y in (0.,.02,.05,.08):
            row=boost(p,y);eps=1.e-6
            derivative=(boost(p,y+eps)[2]-boost(p,y-eps)[2])/(2*eps)
            row.append(abs(derivative-row[3]))
            assert row[-1]<1e-7
            examples.append(row)
    save('plateau',dict(grids=data,grid_columns=['N','cases','active_defect','truncation'],
           cases=['nearest','unfiltered','smooth','radius_four'],case_columns=['momentum_rate','force_error'],
           boosts=examples,boost_columns=['p','rapidity','amplitude','slope','balance','slope_error'],
           tail=tail(),tail_columns=['radius','filter_rms','charge_rms']))
