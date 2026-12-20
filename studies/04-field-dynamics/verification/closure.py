"""Off-shell bracket from the Hamiltonian itself. Diagonal, z-dependent slice.
Density units chosen so b=1, and the reference scalar travels at unit speed.
"""
from fd import *
from scipy.optimize import least_squares
def fixture(n,seed):
    rng=np.random.default_rng(seed); z=2*np.pi*np.arange(n)/n
    def f(k):
        return (rng.normal(size=(k,6))@np.r_[np.sin(np.arange(1,4)[:,None]*z),
              np.cos(np.arange(1,4)[:,None]*z)])/np.sqrt(3)
    g=np.exp(.14*f(3));pi=.42*f(3);a,b=.3*f(2);phi,p=.6*f(2)
    return g,pi,1.+a,1.+b,phi,p
def tests(n,seed,order):
    g,pi,N,M,phi,p=fixture(n,seed);dx=2*np.pi/n
    def D(y):return diff(y,dx,1,order)
    def curvature(m):
        u=np.log(m)*.5
        x,y,z=D(u)
        return -2/m[2]*(diff(u[0]+u[1],dx,2,order)+x*x+y*y+x*y-z*(x+y))
    def roots(m):return np.sqrt(np.prod(m,axis=0))
    def kin(m):
        a=pi*m/roots(m)
        s=(a*a).sum(0);t=a.sum(0)
        return s,t,s-.5*t*t
    # Basis coefficients of F: -R, sum(q_i^2), (sum q_i)^2, R^2, K^2, R K.
    # W is a matter potential and a nonzero cosmological constant.
    def Hd(m,f):
        r=curvature(m);s,t,k=kin(m);v=roots(m)
        matter=(p/v)**2/2 + D(f)**2/(2*m[2])+.17*f*f+.73
        return v*np.array([-r,s,t*t,r*r,k*k,r*k,matter])
    v=roots(g);s,t,k=kin(g);r=curvature(g)
    # Freeze the directional derivative of H with respect to pi first.
    a=g*pi/v
    B=2*g*a;C=2*g*t; K0=B-.5*C
    zero=np.zeros_like(B)
    dg=np.array([zero,B,C,zero,2*k*K0,r*K0,zero])
    dphi=np.zeros((7,n));dphi[-1]=p/v
    # Differentiate only the canonically varied g,phi. All derivatives of
    # the discrete Ricci scalar and all lapse gradients remain in this step.
    def direct(L,R):
        eps=1.e-22
        value=np.zeros((7,7))
        for j in (1,2,4,5,6):
            dr=Hd(g+1j*eps*R*dg[j],phi+1j*eps*R*dphi[j])
            value[:,j]=(dr.imag*L).sum(1)*dx/eps
        return value
    F=direct(N,M)-direct(M,N)
    shift=(N*D(M)-M*D(N))/g[2]
    Lie=shift*D(g)
    Lie[2]+=2*g[2]*D(shift)
    Dgrav=float(np.sum(pi*Lie)*dx)
    Dmatter=float(np.sum(p*shift*D(phi))*dx)
    return F,Dgrav,Dmatter
def data(N,order,count=16):
    r=[tests(N,18329+j,order) for j in range(count)]
    return np.array([t[0] for t in r]),np.array([t[1] for t in r]),np.array([t[2] for t in r])
def stats(n,order):
    F,G,S=data(n,order)
    def residual(p):
        c=np.r_[1.,p[:5],1.]
        return np.einsum('k,ikj,j->i',c,F,c)-G-S+(p[5]-1.)*F[:,6,6]
    y=np.array([1.,-.5,0.,0.,0.,1.])
    signal=np.linalg.norm(G+S)
    controls=[np.zeros(6)]+[v*t for v,t in zip(np.eye(6),(.1,.1,.02,.1,.05,.1))]
    err=[np.linalg.norm(residual(y+v))/signal for v in controls]
    sol=least_squares(residual,[.81,-.32,.01,.04,.012,1.17],ftol=1e-13,xtol=1e-13,gtol=1e-13)
    assert sol.success
    fd=np.linalg.svd(sol.jac,compute_uv=False)
    J=np.einsum('k,ikj,j->i',np.array([1.,1.,-.5,0.,0.,0.,0.]),F,np.array([1.,1.,-.5,0.,0.,0.,0.]))
    return dict(N=n,stencil=order,errors=err,fit=sol.x.tolist(),rank=int(np.linalg.matrix_rank(sol.jac)),
        condition=float(fd[0]/fd[-1]),gravity_res=float(np.linalg.norm(J-G)/np.linalg.norm(G)),
        matter_res=float(np.linalg.norm(F[:,6,6]-S)/np.linalg.norm(S)),fit_res=float(np.linalg.norm(sol.fun)/signal))
def variables():
    rng=np.random.default_rng(12489);mx=0.;ke=0.;inv=0.
    for i in range(40):
        M=rng.normal(size=(3,3));g=M.T@M+np.eye(3)
        A=rng.normal(size=(3,3));B=rng.normal(size=(3,3))
        Pi=(A+A.T)*.5; dg=(B+B.T)*.5
        s=np.sqrt(np.linalg.det(g));gi=np.linalg.inv(g);C=s*gi
        inv=max(inv,peak(g-np.linalg.det(C)*np.linalg.inv(C)))
        T=np.trace(gi@Pi)
        P=.5*T*gi-gi@Pi@gi
        u=g+1.e-20j*dg
        dc=(np.sqrt(np.linalg.det(u))*np.linalg.inv(u)).imag/1.e-20
        mx=max(mx,abs(np.trace(Pi@dc)-s*np.trace(P@dg)))
        ke=max(ke,abs(np.trace(P@g@P@g)-.5*np.trace(P@g)**2-
                    (np.trace(gi@Pi@gi@Pi)-.375*T*T)))
    assert max(mx,ke,inv)<1.e-10
    return [float(mx),float(ke),float(inv)]
def main():
    if Path('closure.json').exists():raise FileExistsError('Already complete.')
    print("BEGIN",os.getpid(),flush=True)
    rows=[stats(n,order) for order in (2,4) for n in (32,64,128,256,512)]
    for r in (rows[4],rows[-1]):print(r['stencil'],r['errors'],r['fit'],r['rank'],flush=True)
    assert max(rows[-1]['errors'][:1])<1e-5 and min(rows[-1]['errors'][1:])>.005
    assert rows[-1]['rank']==6 and max(abs(np.array(rows[-1]['fit'])-[1.,-.5,0.,0.,0.,1.]))<1e-4
    assert rows[-1]['errors'][0]<rows[-2]['errors'][0]/10 and rows[4]['errors'][0]<rows[3]['errors'][0]/3
    save('closure',dict(labels=['reference','change_A','change_trace','R2','K2','RK','speed2'],
         fit=['A','trace','R2','K2','RK','speed2'],fixed_seeds=[18329,18344],rows=rows,
         conductance_errors=variables()))
if __name__=='__main__':main()
