"""Free scalar stress test: all three bracket defects and vacuum trace.
The normal-tangential target includes the prescribed background metric response.
"""
from triple_cell import record, math, np, norm


def operators(n):
    a=2*np.pi/n
    h=np.sin(a)
    identity=np.eye(n)
    shift=np.roll(identity,-1,axis=0)
    D=(shift-shift.T)/(2*h)
    forward=(shift-identity)/h
    x=a*np.arange(n)
    y,m,x1=np.cos(x),np.sin(x),np.ones(n)
    zero=np.zeros_like(D)
    def link(f):
        return forward.T @ (np.diag((f+shift @ f)/2) @ forward)
    def c(f,v):
        return np.block([[link(f)+v*np.diag(f),zero],[zero,np.diag(f)]])
    def d(z):
        t=np.diag(z) @ D
        return np.block([[zero,t.T],[t,zero]])
    J=np.block([[zero,identity],[-identity,zero]])
    def pb(f,g):
        return f @ J @ g-g @ J @ f
    def defects(v):
        f=m*(D @ y)-y*(D @ m)
        g=m*(D @ y)+y*(D @ m)
        b=np.block([[link(f)+v*np.diag(g),zero],[zero,np.diag(f)]])
        return [pb(d(x1),d(y))-d(D @ y),
                pb(c(x1,v),c(y,v))-d(D @ y),
                pb(d(m),c(y,v))-b]
    return defects


def scan(n, width=.35):
    a=2*np.pi/n
    angle=a*np.arange(n)
    h=np.sin(a)
    d=np.sin(angle)/h
    e2=4*np.sin(angle/2)**2/h**2
    mass2=(1+e2[:,None]+e2[None,:]).ravel()
    f=np.fft.fft(np.eye(n),axis=0,norm='ortho')
    def fourier(k):
        return np.stack([f @ k[i*n:(i+1)*n,j*n:(j+1)*n] @ f.conj().T
                         for i in range(2) for j in range(2)])
    # Each residual is affine in 1+transverse momentum squared.
    defects=operators(n)
    k0=[fourier(v) for v in defects(0.)]
    k1=[fourier(v) for v in defects(1.)]
    extra=[fourier(v) for v in defects(3.)]
    res=[]
    for t,u,z in zip(k0,k1,extra):
        affine_error=float(np.max(abs(t+3*(u-t)-z)))
        assert affine_error<1e-8
        # Products of at most two unit harmonics have no other Fourier bands.
        mask=abs(np.rint(np.fft.fftfreq(n)*n))<=2
        index=(np.arange(n)[:,None]-np.arange(n)[None,:])%n
        keep=mask[index]
        if np.any(~keep):
            assert np.max(abs(t[:,~keep]))<1e-8 and np.max(abs(u[:,~keep]))<1e-8
        i,j=np.where(keep)
        m0,m1=t[:,i,j],(u-t)[:,i,j]
        raw,filtered,trace=0.,0.,0.
        for start in range(0,len(mass2),192):
            value=mass2[start:start+192,None]
            a0,b,c,p=m0[:,None,:]+value[None,:,:]*m1[:,None,:]
            w=np.sqrt(e2[i][None,:]+value)
            y=np.sqrt(e2[j][None,:]+value)
            zz=a0/np.sqrt(w*y)-p*np.sqrt(w*y)+1j*(b*np.sqrt(y/w)+c*np.sqrt(w/y))
            pair=abs(zz)**2/8
            raw+=float(pair.sum())
            filtered+=float(np.sum(pair*np.exp(-width**2*(w+y)**2)))
            trace+=float(np.sum((a0/w+p*w)[:,i==j]).real/4)
        res.append(dict(vacuum_mean=trace,raw_pair=math.sqrt(raw),
                        time_filtered_pair=math.sqrt(filtered),affine_error=affine_error))
    # A separate translationally invariant covariance sum, no bracket matrices.
    omega=np.sqrt(e2[:,None]+mass2[None,:])
    gamma=float(np.mean((1-np.cos(angle[:,None]))*omega+
                    (e2-d*d)[:,None]/omega)/2)
    predicted=gamma*n**3/2
    assert max(abs(r["vacuum_mean"]) for r in res[:2])<1e-9
    rel=abs(res[-1]["vacuum_mean"]-predicted)/predicted
    assert rel<1e-10
    return dict(n=n,Gamma=gamma,central_prediction=predicted,central_relative_error=rel,
                counterterm_per_site=-gamma/6,brackets=res)


def direct_3d():
    n=5
    a=2*np.pi/n
    h=np.sin(a)
    count=n**3
    v=np.eye(count)
    shift=[np.roll(v.reshape(n,n,n,count),-1,axis=i).reshape(count,count) for i in range(3)]
    D=[(u-u.T)/(2*h) for u in shift]
    F=[(u-v)/h for u in shift]
    rng=np.random.default_rng(725)
    X=rng.normal(size=(3,count))
    N=rng.normal(size=count)
    force=sum(np.diag(x) @ op for x,op in zip(X,D))
    mat=sum(t.T @ np.diag((N+u @ N)/2) @ t for t,u in zip(F,shift))+np.diag(N)
    sq=sum(t.T @ t for t in F)+v
    eig,u=np.linalg.eigh(sq)
    qq=(u/np.sqrt(eig)) @ u.T/2
    pp=(u*np.sqrt(eig)) @ u.T/2
    actual=float(np.trace(force @ np.diag(N) @ pp)-np.trace(force.T @ mat @ qq))
    # Direct flat-background stress variation contraction.
    slope=[np.diag(f @ qq @ f.T) for f in F]
    local=np.array([.5*(s+t.T @ s) for s,t in zip(slope,shift)])
    div=sum(d @ x for d,x in zip(D,X))
    adv=sum(x*(d @ N) for x,d in zip(X,D))
    target=.5*float(np.diag(pp) @ (adv-N*div)+(np.diag(qq)+local.sum(0)) @ (adv+N*div))
    for i in range(3):
        for j in range(3):
            shear=local[i] if i==j else np.diag(D[i] @ qq @ D[j].T)
            target-=float((N*(D[i] @ X[j])) @ shear)
    gamma=scan(n)["Gamma"]
    predicted=-gamma*adv.sum()
    assert abs(actual-target-predicted)<1e-9
    return dict(n=n,actual=actual,target=target,defect=actual-target,
                prediction=float(predicted),after_uniform_counterterm=float(actual-target-predicted))


def run():
    rows=[scan(n) for n in (7,15,31,63,127)]
    assert all(rows[-1]["brackets"][j]["time_filtered_pair"] <
               rows[-2]["brackets"][j]["time_filtered_pair"] for j in range(3))
    return dict(scope="one massive free scalar; cubic periodic grid, hbar=1",tau=.35,
                order=["DD","CC","DC"],random_spatial_probe=direct_3d(),rows=rows)


if __name__=='__main__':
    record(run)
