"""Two independently varied kinetic channels. No fitted continuum request in the curvature action."""
from pathmesh import *
def gradients(m,P,N,M):
    G=t.zeros_like(P,requires_grad=True)
    g=I+.5*(G+T(G));z=t.zeros_like(N)
    h=m.density(g,0*G,z,z)
    L=t.autograd.grad((N*h).sum(),G,retain_graph=True)[0]
    R=t.autograd.grad((M*h).sum(),G)[0]
    Q=P.clone().requires_grad_(True)
    Z=m.gather(.5*(Q+T(Q)))
    terms=((Z*Z).sum((-1,-2)),Z.diagonal(dim1=-2,dim2=-1).sum(-1)**2)
    row=[]
    for V in terms:
        U=V.mean(0)
        a=t.autograd.grad((M*U).sum(),Q,retain_graph=True)[0]
        b0=t.autograd.grad((N*U).sum(),Q,retain_graph=True)[0]
        row.append(float((L*a-R*b0).sum()/N.numel()))
    X=t.stack((z,z,z),-1)
    W=m.target(I+0*G.detach(),N,M,X,X)[0]
    target=float(m.momentum(I+0*P,P,z,z,W))
    return row+[target]
def spin(seed):
    t.manual_seed(seed)
    g=t.randn(320,3,3)*.33
    g=I+g@T(g)
    p=t.randn_like(g)
    p=.5*(p+T(p))
    u=t.randn_like(g)
    e=frame(g)
    v=det(e)
    tc=(p*g).sum((-1,-2))
    def single(K,H):return (T(e)*cross(K.roll(-1,-2),H.roll(1,-2))).sum((-1,-2))
    def unwrap(U):
        r=cayley(.19*U)
        # Inverse Cayley and axial matrix commutator, with a spectator component.
        return 2/.19*(r-I)@T(invT(r+I))
    def turn(U,V):
        a=unwrap(U.roll(-1,-2));b0=unwrap(V.roll(1,-2))
        return (T(e)*axial(a@b0-b0@a)).sum((-1,-2))
    expected=(2*(T(g@p)*(g@p)).sum((-1,-2))-tc**2)/v
    dif=[]
    for beta in (-1.,-1./3,0.):
        k=(2*g@p+beta*tc[:,None,None]*I)@T(e)/v[...,None,None]
        h0=.5*(turn(u+k,u-k)+turn(u-k,u+k))-single(u,u)
        dif.append(mx(h0-expected))
    assert max(dif[:2])<1.e-9 and dif[-1]>.1
    return dif
if __name__=='__main__':
    if Path('calibrate.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('CALIBRATE',os.getpid(),flush=True)
    m=Mesh(12,2)
    rows=[]
    for seed in (9213,561,2422,8422,81211):
        _,P,_,_,N,M,_,_=data(12,1,seed)
        T0=P.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None]*I/3
        for A in (P-T0,T0,P):
            rows.append(gradients(m,A,N,M));gc.collect()
    A=np.array(rows)
    fit=np.linalg.solve(A[:2,:2],A[:2,2])
    answer=np.roots([6.,4.,1.+fit[1]/fit[0]])
    res=peak(A[2:,:2]@fit-A[2:,2])
    bad=peak(A[:,:2]@(-fit)-A[:,2])
    assert res<1.e-11 and bad>1.e-3 and peak(fit-[2.,-1.])<1.e-11
    diff=spin(72190)
    print('FIT',fit,answer,diff,flush=True)
    save('calibrate',dict(rows=rows,columns=['trace_square','squared_trace','momentum'],
        fit=fit.tolist(),condition=float(np.linalg.cond(A[:2,:2])),
        trace_ratios=answer.tolist(),holdout_max=res,same_sign=bad,
        inverse_rotation=diff,spin_samples=320,torch=str(t.__version__)),
        ('stencil.py','pathmesh.py','corner.py','link_core.py'))
