"""Compare the geometry at the same scalar reading, retaining one causal sublattice."""
from diamond22 import *
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import roots_legendre
reading=.7*math.log(1.8)
def measures(t,P,Q,L,der,w):
    assert peak(der)<1
    V=t*np.exp(L*.25)*t**(-.25)*np.sqrt(1-der*der)
    mean=lambda x:float(w@(V*x)/(w@V))
    return np.array([float(w@V),mean(t),mean(P),math.sqrt(mean(Q**2)),mean(P*t)])
def exact(z,pol):
    t=np.array([brentq(lambda x:reference(x,y,pol)[2]-reading,1.,2.5,xtol=1e-14) for y in z])
    P,Q,J,L=reference(t,z,pol)
    d=.075*j0(3*t)*np.sin(3*z)/(.7/t-.075*j1(3*t)*np.cos(3*z))
    assert peak(J-reading)<1e-12
    return t,P,Q,L,d
def ref(N,pol):
    z,w=roots_legendre(N)
    return measures(*exact((z+1)*math.pi/2,pol),w/2)
def run(n,pol,target):
    h=math.pi/n;z=h*np.arange(n+1)
    plus=np.r_[np.arange(1,n+1),n-1];minus=np.abs(np.arange(n+1)-1)
    j=np.arange(n+1);k=j%2
    t=1+h*k
    P,Q,u,l=reference(t,z,pol)
    W=P if pol else lift(P,Q)
    dist=lambda x,y:(x-y)**2 if pol else square(x,y)
    edges=(1-2*k[:-1])*(1+.5*h)/h*(dist(W[1:],W[:-1])+2*np.diff(u)**2)
    L=l[0]+np.r_[0.,np.cumsum(edges)]
    # Only active local registers are passed from one cut to the next.
    count=n//4+1
    data=np.zeros((count,n+1,5))
    data[0]=np.stack([t,u,P,Q,L],1)
    for m in range(0,n//2):
        idx=j[k==m%2];i=plus[idx];b=minus[idx]
        c=1+(m+.5)*h;d=c+h;r=c/d
        A,B,C=W[idx],W[i],W[b]
        out=(1+r)*.5*(B+C)-r*A if pol else next3(A,B,C,r)
        nu=(1+r)*.5*(u[i]+u[b])-r*u[idx]
        L[idx]=L[i]+d/h*(dist(out,B)+2*(nu-u[i])**2)
        assert peak(L[idx]-L[b]-d/h*(dist(out,C)+2*(nu-u[b])**2))<1e-8
        W[idx]=out;u[idx]=nu
        a,b0=(out,0*out) if pol else coord(out)
        data[1+m//2,idx]=np.stack([np.full_like(nu,1+(m+2)*h),nu,a,b0,L[idx]],1)
    assert np.diff(data[...,1],axis=0).min()>0
    outs=np.stack([CubicSpline(X[:,1],X[:,[0,2,3,4]],extrapolate=False)(reading)
                   for X in data.transpose(1,0,2)])
    t,P,Q,L=outs.T
    deriv=CubicSpline(z,t,bc_type='clamped')(z,1)
    actual=measures(t,P,Q,L,deriv,np.r_[1.,np.tile([4.,2.],n//2-1),4.,1.]/(3*n))
    ideal=exact(z,pol)
    assert np.isfinite(actual).all()
    return [n,actual.tolist(),peak(actual-target),peak(t-ideal[0]),peak(deriv),
               peak(deriv-ideal[-1]),float(np.ptp(t))]
if __name__=='__main__':
    if Path('physicalcut.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('PHYSICALCUT',os.getpid(),flush=True)
    out=[]
    for pol in (True,False):
        a=ref(128,pol)
        assert peak(a-ref(256,pol))<1e-11
        r=[run(n,pol,a) for n in (24,48,96,192,384,768)]
        assert r[-1][2]<1.e-4
        print('CUT',pol,r[-1],flush=True)
        out.append(dict(polarized=pol,target=a.tolist(),samples=r))
    save('physicalcut',dict(cases=out,reading=reading,
         observables=['volume','area','P','rms_Q','area_P'],
         columns=['N','measured','max_error','time_error','max_slope','slope_error','time_range']),
         ('diamond22.py',))
