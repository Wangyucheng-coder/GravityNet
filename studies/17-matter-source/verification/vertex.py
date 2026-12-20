"""Analytic lattice source. Four-vector components ordered t,x,y,z, covector (-Omega,D).
Independent nearest-neighbor formula, on-shell, off-shell, locality and cone tests.
"""
from fd import *
from numpy.polynomial.polynomial import polyval,polymul
def coeff(m):
    return np.array([math.comb(2*r,r)/(4**r*(2*r+1)) for r in range(m+1)])
def wt(theta,m):
    s=np.sin(theta/2)
    return 2*s*polyval(s*s,coeff(m))
def wprime(theta,m):
    s=np.sin(theta/2)
    return np.cos(theta/2)*polyval(s*s,coeff(m)*(2*np.arange(m+1)+1))
def symbol(k,kp,m,a):
    p=coeff(m)
    q=kp-k
    z,zp,w=[np.sin(.5*a*v)**2 for v in (k,kp,q)]
    f=polyval(w,p)
    g=np.r_[0.,polymul(p,p)]
    divided=sum(v*sum((zp**r*z**(j-1-r) for r in range(j))) for j,v in enumerate(g) if j)
    W=(2/a)*np.sin(.5*a*(k+kp))*divided/f
    # Clear the two possible denominators for each component, no low-order cost.
    power=2*((m+2)//2)
    F=np.prod((1-(1-f)**power)**2,axis=-1)
    return wt(a*k,m)/a,wt(a*kp,m)/a,wt(a*q,m)/a,W,F
def outer(u,v):return np.einsum('...i,...j->...ij',u,v)
def stress(k,kp,m,a,mass,offset):
    d,e,Q,W,F=symbol(k,kp,m,a)
    K=(d*d).sum(-1)+mass**2;Kp=(e*e).sum(-1)+mass**2
    w=np.sqrt(K)+offset[0];v=np.sqrt(Kp)+offset[1]
    tail=(Q*Q).sum(-1)-K-Kp+2*v*w
    s=np.concatenate([(w+v)[...,None],W],-1)
    q=np.concatenate([(v-w)[...,None],Q],-1)
    g=np.diag([-1.,1.,1.,1.])
    S=F[...,None,None]/2*(outer(s,s)-outer(q,q)+tail[...,None,None]*g)
    direct=((q@g)[...,None,:]@S)[...,0,:]
    rhs=F[...,None]/2*((Kp-v*v)[...,None]*(s-q)-(K-w*w)[...,None]*(s+q))
    return S,peak(direct-rhs),peak(direct),peak((Q*W).sum(-1)-(Kp-K)),F
def nearest(k,kp,mass,a):
    d,e=2*np.sin(.5*a*k)/a,2*np.sin(.5*a*kp)/a
    c,b=np.cos(.5*a*k),np.cos(.5*a*kp)
    w,v=[np.sqrt((z*z).sum(-1)+mass**2) for z in (d,e)]
    L=(d*e*np.cos(.5*a*(kp-k))).sum(-1)
    T=np.zeros(k.shape[:-1]+(4,4))
    T[...,0,0]=v*w+mass**2+L
    T[...,0,1:]=T[...,1:,0]=w[...,None]*e*c+v[...,None]*d*b
    T[...,1:,1:]=outer(d*b,e*c)+outer(e*c,d*b)+(w*v-mass**2-L)[...,None,None]*np.eye(3)
    return T
def sample(m):
    rng=np.random.default_rng(2626+m)
    n=4096
    a=.76;mass=.31
    k,kp=rng.uniform(-math.pi/a,math.pi/a,(2,n,3))
    kp[:100,1]=k[:100,1]
    kp[100:120]=k[100:120]
    S,ward,res,pair,F=stress(k,kp,m,a,mass,(0.,0.))
    if not m:assert peak(S-nearest(k,kp,mass,a))<1e-10
    off=stress(k,kp,m,a,mass,rng.normal(size=(2,n)))
    Q=wt(a*(kp-k),m)/a
    d,e=wt(a*k,m)/a,wt(a*kp,m)/a
    energy=lambda z:np.sqrt((z*z).sum(-1)+mass**2)
    cone=np.linalg.norm(Q,axis=-1)-abs(energy(d)-energy(e))
    w=energy(d)
    vec=np.concatenate([w[...,None],d*wprime(a*k,m)],-1)
    fwd=peak(stress(k,k,m,a,mass,(0.,0.))[0]-2*outer(vec,vec))
    # Fold one leg by a reciprocal vector. Odd half-cell components must flip.
    shift=np.array([0.,2*math.pi/a,0.])
    Z=np.diag([1.,1.,-1.,1.])
    folded=peak(stress(k,kp+shift,m,a,mass,(0.,0.))[0]-Z@S@Z)
    assert min(F)>0 and cone.min()>-1e-10
    assert max(ward,res,pair,off[1],fwd,folded)<1e-9
    return [m,res,off[1],pair,fwd,folded,float(F.min()),float(cone.min()),
            peak(S-nearest(k,kp,mass,a)) if m==0 else None]
def limit(m):
    k=np.array([.31,.55,-.87]);kp=np.array([-.34,.89,.41]);mass=.29
    w,v=[np.sqrt((x*x).sum()+mass**2) for x in (k,kp)]
    b=np.r_[w,k];c=np.r_[v,kp];g=np.diag([-1.,1.,1.,1.])
    target=outer(b,c)+outer(c,b)-g*(b@g@c+mass**2)
    return [peak(stress(k,kp,m,a,mass,(0.,0.))[0]-target) for a in (.8,.4,.2,.1,.05)]
if __name__=='__main__':
    if Path('vertex.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('VERTEX',os.getpid(),flush=True)
    rows=[]
    for m in (0,1,2,3,5):
        v=sample(m)
        print('V',m,'%.5g %.5g'%(v[1],v[5]),flush=True)
        rows.append(v)
    save('vertex',dict(rows=rows,columns=['degree','on_shell','off_shell','secant',
        'forward','folding','min_filter','min_cone_margin','direct_nearest'],
        spacing=[.8,.4,.2,.1,.05],continuum=[limit(m) for m in range(4)],samples_each=4096))
