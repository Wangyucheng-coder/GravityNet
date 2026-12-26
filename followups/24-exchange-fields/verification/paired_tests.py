"""Cosine and sine residuals in position space, including nonuniform widths.
Fit the derivative stencil directly on the first r harmonics.  This test does
not reuse the Fourier-pair sum used for the reference vacuum."""
from triple_cell import np, record


def symmetric(b):
    return (b+b.T)*.5


def gaussian(b):
    return .5*float((symmetric(b)**2).sum())


def oscillator(b, occ):
    # Squared norm at hbar=1 from the mutually orthogonal final number states.
    # The diagonal has only pair terms because P and Q are Weyl ordered.
    i,j=np.triu_indices(len(occ),1)
    x,y=occ[i],occ[j]
    off=.25*((b[i,j]+b[j,i])**2*((x+1)*(y+1)+x*y) +
             (b[i,j]-b[j,i])**2*((x+1)*y+x*(y+1)))
    diag=.25*b.diagonal()**2*((occ+1)*(occ+2)+occ*(occ-1))
    return float(off.sum()+diag.sum())


def conjugate(b,u,t):
    return (u.T @ b @ u)*np.exp(.5*(t[:,None]-t[None,:]))


def check(s,r):
    a=2*np.pi/s
    dim=s**3
    rng=np.random.default_rng(23201+10*s+r)
    k=np.arange(1,r+1)
    w=np.linalg.solve(2*np.sin(a*np.outer(k,k)),k)
    shift=np.roll(np.eye(s),-1,axis=0)
    D=sum(wj*(np.linalg.matrix_power(shift,int(j))-
              np.linalg.matrix_power(shift.T,int(j))) for wj,j in zip(w,k))
    m=s//2
    edge=float(2*w @ np.sin(a*m*k))
    floor=s*edge*(1+2*edge)/2
    dx=np.kron(D,np.eye(s*s))
    coord=np.repeat(np.arange(s)*a,s*s)
    # On the axis A0 is sqrt(-D^2) with eigenvalue 1 on the constant mode.
    e,v=np.linalg.eigh(D.T@D+np.ones((s,s))/s)
    root=np.kron((v*e**.25)@v.T,np.eye(s*s))
    inv=np.kron((v*e**(-.25))@v.T,np.eye(s*s))
    B=[]
    for y in (np.cos(coord),np.sin(coord)):
        op=y[:,None]*dx
        residual=dx@op-op@dx-(dx@y)[:,None]*dx
        B.append(root@residual@inv)
    L=[b@b.T-b.T@b for b in B]
    stationary=float(np.linalg.norm(L[0]+L[1]))
    floor_err=max(abs(np.sqrt(gaussian(b))-floor) for b in B)
    assert stationary<1e-8 and floor_err<1e-9
    # Descend just the cosine term. Its partner must compensate the drop.
    h,u=np.linalg.eigh(L[0])
    assert np.max(abs(h))>1e-6
    single=[float(np.sqrt(gaussian(conjugate(b,u,-.04*h/np.max(abs(h)))))/floor)
            for b in B]
    assert single[0]<1.<single[1] and sum(x*x for x in single)>2.
    # Dense non-translation-invariant geodesic through the stationary point.
    u=np.linalg.qr(rng.normal(size=(dim,dim)))[0]
    t=rng.uniform(-1.,1.,dim)
    direct=[u.T@b@u for b in B]
    def values(z):
        return [b*np.exp(.5*z*(t[:,None]-t[None,:])) for b in direct]
    scans=[sum(gaussian(b) for b in values(z))/(2*floor**2)
           for z in (-1.,-.5,0.,.5,1.)]
    convexity=float(min(np.diff(scans,2)))
    assert min(scans)>1.-1e-10 and convexity>0.
    occ=rng.integers(0,4,size=dim).astype(float)
    std=np.sqrt(occ+.5)
    exact=bound=0.
    for b in values(.5):
        assert abs(oscillator(b,np.zeros(dim))-gaussian(b))<1e-8
        exact+=oscillator(b,occ)
        bound+=gaussian(b*std[None,:]/std[:,None])
    assert exact>=bound>=2*floor**2-1e-8
    return dict(S=s,r=r,dimension=dim,optimal_norm=floor,attainment_error=floor_err,
                stationary_error=stationary,cosine_descent_ratios=single,
                random_width_mean_square_ratios=scans,minimum_second_difference=convexity,
                particles=int(sum(occ)),number_state_rms=np.sqrt(exact/2.),
                quadratic_witness_rms=np.sqrt(bound/2.))


def run():
    return dict(hbar=1,steps=[-1.,-.5,0.,.5,1.],
                cases=[check(s,r) for s,r in [(5,1),(7,2),(9,3)]])


if __name__=="__main__":
    record(run)
