"""Direct nonlinear brackets on genuinely three-dimensional unconstrained fields."""
from pathmesh import *
def measure(mesh,dat,eps,tag=-1):
    if psutil.virtual_memory().available<8*2**30:raise MemoryError()
    if time.perf_counter()-t0>315:raise TimeoutError()
    H,P,Q,U,N,M,X,Y=dat
    Z=[(eps*x).detach().requires_grad_(True) for x in (H,P,Q,U)]
    G,p,q,u=Z
    g=I+.5*(G+T(G));pi=.5*(p+T(p))
    h=mesh.density(g,pi,q,u,tag)
    def grad(f,keep):return t.autograd.grad(f,Z,retain_graph=keep)
    L=grad((N*h).mean(),True);R=grad((M*h).mean(),False)
    g=I+.5*(G+T(G));pi=.5*(p+T(p))
    V=grad(mesh.momentum(g,pi,q,u,X),True)
    W=grad(mesh.momentum(g,pi,q,u,Y),False)
    def pb(A,B):
        return float(sum((A[i]*B[i+1]-A[i+1]*B[i]).sum() for i in [0,2])*mesh.n**3)
    lhs=np.array([pb(L,R),pb(V,L),pb(V,W)])
    with t.no_grad():
        B,J,K=mesh.target(g,N,M,X,Y)
        rhs=np.array([float(mesh.momentum(g,pi,q,u,B)),float((J*h).mean()),
                      float(mesh.momentum(g,pi,q,u,K))])
    err=lhs-rhs
    assert np.isfinite(err).all()
    print('BR',mesh.n,mesh.w,eps,*['%.4g'%q for q in err],flush=True)
    return [eps,lhs.tolist(),rhs.tolist(),err.tolist()]
def experiment(n,w,amps,mode=1,rotation=False,tag=-1):
    mesh=Mesh(n,w,rotation=rotation)
    dat=data(n,mode)
    out=[]
    for eps in amps:
        out.append(measure(mesh,dat,eps,tag))
        gc.collect()
    return dict(n=n,band=w,rotation=rotation,tag=tag,frequency=mode,rows=out)
if __name__=='__main__':
    if Path('bracket.json').exists():raise FileExistsError('Use a fresh directory')
    print('BRACKET',os.getpid(),flush=True)
    a=(.24,.12,.06,.03)
    out=[experiment(12,0,a),experiment(12,2,a),experiment(12,2,a,rotation=True),
         experiment(12,2,a,tag=1),experiment(12,2,(.16,),mode=3),
         experiment(20,4,(.24,.12,.06)),experiment(20,4,(.16,),mode=5)]
    save('bracket',dict(columns=['amplitude','left','right','error'],order=['HH','DH','DD'],
         cases=out,torch=str(t.__version__)),('stencil.py','pathmesh.py','corner.py','link_core.py'))
