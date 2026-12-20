"""Static massless tensor exchange on the infinite lattice, lattice spacing one."""
from vertex import *
from scipy.special import roots_legendre,ive
from scipy.integrate import quad
def rule(n,x,y):
    u,w=roots_legendre(n)
    return .5*(x+y)+.5*(y-x)*u,.5*(y-x)*w
def kernel(m,n,points):
    ks=np.arange(1+max(max(x) for x in points))
    P=np.array(points).T
    def product(axis):return np.prod(axis[P],axis=0)
    t,w=rule(n,0.,1.)
    x,u=rule(3*n,0.,math.pi)
    z=(np.cos(np.outer(ks,x))*(u/math.pi))@np.exp(-np.outer(wt(x,m)**2,t))
    result=product(z)@w
    cut=16.
    r,wr=rule(3*n,0.,1.)
    # For t>=1 set s=1/sqrt(t), theta=s*u. All powers of s cancel.
    for l,h in [(0.,math.pi/cut),(math.pi/cut,1.)]:
        v,w=rule(n,l,h)
        for s,a in zip(v,w):
            U=min(math.pi/s,cut)
            y=r*U*s
            amp=wr*(U/math.pi)*np.exp(-(wt(y,m)/s)**2)
            Q=np.cos(np.outer(ks,y))@amp
            result+=2*a*product(Q)
    return result
def bessel(y):
    # Separate scaled Bessel formula for the nearest-neighbor rule.
    def integrand(r):
        if r<1.e-4:
            # t=r^-2-1. First two asymptotic terms in each 1D kernel.
            val=(4*math.pi*(1-r*r))**(-1.5)
            return 2*val*(1-sum(4*j*j-1 for j in y)*r*r/(16*(1-r*r)))
        t=1/r**2-1
        return 2*np.prod(ive(np.array(y),2*t))/r**3
    return quad(integrand,0.,1.,epsabs=1.e-13,epsrel=1.e-12,limit=140)[0]
def infinite(m):
    R=(2,3,4,6,8,12,16)
    sites=[(0,0,0),(1,0,0),(2,0,0),(1,1,0)]+[
        x for j in R for x in ((3*j,0,0),(2*j,2*j,j))]
    A=kernel(m,96,sites);B=kernel(m,156,sites)
    err=peak(A-B)
    lap=bess=None
    if m==0:
        lap=max(abs(6*(B[0]-B[1])-1),abs(6*B[1]-B[0]-B[2]-4*B[3]))
        bess=peak(B-np.array([bessel(x) for x in sites]))
        assert lap<1.e-10 and bess<1.e-10
    assert err<1.e-10
    rows=[]
    for i,j in enumerate(R):
        r=3*j
        u,v=[float(4*math.pi*r*f-1) for f in B[4+2*i:6+2*i]]
        rows.append([r,u,v,u*r**(2*m+2),v*r**(2*m+2)])
    return dict(degree=m,origin=float(B[0]),rows=rows,quadrature=err,poisson=lap,bessel=bess)
def exchange(m,x,m1,m2):
    q=x*np.array([.6,.8,0.])
    g=np.diag([-1.,1.,1.,1.])
    def matter(p,r):
        H=stress(-.5*p,.5*p,m,1.,r,(0.,0.))[0]
        w=math.sqrt(r*r+np.sum(wt(p/2,m)**2))
        return H/(2*w)
    A=matter(q,m1);B=matter(-q,m2)
    flux=(g@A@g*B).sum()
    trace=(g*A).sum()*(g*B).sum()
    norm=.5*m1*m2
    ward=max(peak(np.r_[0.,wt(q,m)]@M) for M in (A,B))
    assert ward<1e-9
    return [x,float((flux-.5*trace)/norm),float(flux/norm),ward]
if __name__=='__main__':
    if Path('staticpole.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('POLE',os.getpid(),flush=True)
    grids=[]
    for m in (0,1):
        if time.perf_counter()-t0>140:raise TimeoutError()
        x=infinite(m);grids.append(x)
        print('K',m,x['rows'][-1],x['quadrature'],flush=True)
    data=[]
    for m in (0,1,2):
        data.append([exchange(m,x,.73,1.92) for x in (.3,.1,.01,.001,1.e-5)])
        assert abs(data[-1][-1][1]-1)<1e-8 and abs(data[-1][-1][2]-2)<1e-8
    save('staticpole',dict(grids=grids,columns=['radius','axial_relative','diagonal_relative',
      'axial_scaled','diagonal_scaled'],exchange=data,exchange_columns=['q','ratio','without_trace','ward'],
      masses=[.73,1.92]),('vertex.py',))
