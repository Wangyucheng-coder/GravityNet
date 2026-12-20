"""Linear TT projection and free oscillator quantization.
Ray checks in a static patch use a prescribed lapse, not a body model.
"""
from fd import *
from scipy.linalg import norm
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def spin(theta,rng):
    d=2*np.sin(theta/2)
    w=norm(d);k=d/w
    u=np.cross(k,np.eye(3)[np.argmin(abs(k))])
    u/=norm(u);v=np.cross(k,u)
    plus=(np.outer(u,u)-np.outer(v,v))/math.sqrt(2.)
    cross=(np.outer(u,v)+np.outer(v,u))/math.sqrt(2.)
    right=(plus+1j*cross)/math.sqrt(2.)
    angle=.371
    R=np.cos(angle)*np.eye(3)+(1-np.cos(angle))*np.outer(k,k)+np.sin(angle)*np.cross(k,np.eye(3)).T
    err=norm(R@right@R.T-np.exp(-2j*angle)*right)
    P=np.eye(3)-np.outer(k,k)
    projector=.5*(np.einsum('ik,jl->ijkl',P,P)+np.einsum('il,jk->ijkl',P,P)-np.einsum('ij,kl->ijkl',P,P))
    S=np.stack([plus.ravel(),cross.ravel()])
    F=projector.reshape(9,9)
    err=max(err,norm(F-S.T@S),norm(F@F-F),norm(S@S.T-np.eye(2)))
    assert np.linalg.matrix_rank(F)==2
    wrong=0.
    for _ in range(6):
        T=rng.normal(size=(3,3));T=.5*(T+T.T)
        j=T@k;r=k@j
        # (-w,d) is the covector, source entries carry upper indices.
        rel=r*r-2*(j@j)+(T*T).sum()-.5*(np.trace(T)-r)**2
        tt=norm(S@T.ravel())**2
        omit=norm(P@T@P)**2
        err=max(err,abs(rel-tt))
        wrong=max(wrong,abs(omit-tt))
    assert err<1.e-10 and wrong>1.e-6
    return [float(w),float(err),float(wrong)]
def oscillator(omega):
    n=17
    a=np.diag(np.sqrt(np.arange(1,n,dtype=float)),1)
    h=math.sqrt(2/omega)*(a+a.T)
    p=-1j*math.sqrt(omega/8)*(a-a.T)
    H=2*(p@p)+omega**2*(h@h)/8
    ref=omega*(np.arange(n)+.5)
    err=norm((H-np.diag(ref))[:n-1,:])
    defect=norm(h@p-p@h-1j*np.eye(n))
    assert err<1.e-10 and abs(defect-n)<1.e-10
    return dict(omega=omega,first_gap=float((H[1,1]-H[0,0]).real),
          error_before_top=float(err),commutator_defect=float(defect))
def ray(a,m,w):
    def energy(p):return math.sqrt(m*m+(2/a*math.sin(.5*a*p))**2)
    def slope(p):return math.sin(a*p)/(a*energy(p))
    p=brentq(lambda z:slope(z)-w,0.,1.2*m)
    exact=2*w*w-math.cos(a*p)
    def f(t,y):return [(1+y[0])*slope(y[1]),-energy(y[1])]
    def vel(t):
        s=solve_ivp(f,[0.,t],[0.,p],method="DOP853",atol=1.e-14,rtol=1.e-13)
        assert s.success
        return f(t,s.y[:,-1])[0]
    dt=1.e-4
    observed=(vel(-2*dt)-8*vel(-dt)+8*vel(dt)-vel(2*dt))/(12*dt)
    assert abs(exact-observed)<1.e-9
    return [a,m,w,p,exact,float(observed)]
if __name__=='__main__':
    if Path('quantwave.json').exists():raise FileExistsError("fresh directory")
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('QUANTWAVE',os.getpid(),flush=True)
    gen=np.random.default_rng(18471)
    pole=spin(np.pi*np.arange(1,4)*.25,gen)
    r=np.array([spin(t,gen) for t in gen.uniform(-np.pi,np.pi,(200,3))])
    o=oscillator(pole[0])
    v=[ray(a,m,w) for w in (0.,.2) for a in (.4,.2,.1,.05) for m in (1.,2.)]
    print('RESULTS',o,max(r[:,1]),min(r[:,2]),v[-1],flush=True)
    save('quantwave',dict(seed=18471,probes=200,witness=pole,projection_error=float(max(r[:,1])),
          min_wrong_trace_signal=float(min(r[:,2])),oscillator=o,rays=v,
          columns=['a','mass','initial_speed','p0','formula','integrated']))
