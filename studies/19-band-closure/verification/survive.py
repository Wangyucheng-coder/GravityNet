"""Independent free quadratic form, zone edge, and metric radiation vertex."""
from pathmesh import *
def free(mesh):
    n=mesh.n
    t.manual_seed(1219)
    H=t.randn(n,n,n,3,3);H=.5*(H+T(H))
    P=t.randn_like(H);P=.5*(P+T(P))
    q,u=t.randn(2,n,n,n)
    tr=lambda x:x.diagonal(dim1=-2,dim2=-1).sum(-1)
    a=t.tensor(0.,requires_grad=True)
    h=mesh.density(I+a*H,a*P,a*q,a*u).mean()
    first=t.autograd.grad(h,a,create_graph=True)[0]
    second=.5*float(t.autograd.grad(first,a)[0])
    D=mesh.diff
    s=tr(H)
    ref=2*(P*P).sum((-2,-1))-tr(P)**2+.5*(u**2+.49*q*q)
    for k in range(3):
        ds=D(s,0,k)
        v=sum(D(H[...,i,k],pos(i,k),i) for i in range(3))
        dh=tensor9(lambda i,j:D(H[...,i,j],pos(i,j),k))
        ref=ref+.125*((dh*dh).sum((-2,-1))-2*v*v+2*v*ds-ds*ds)+.5*D(q,0,k)**2
    expected=float(ref.mean())
    return [second,expected,abs(second-expected),abs(float(first))]
def boundary(mesh):
    n=mesh.n
    y=(1.-2.*(t.arange(n)%2))[:,None,None].expand(n,n,n)
    H=t.zeros(n,n,n,3,3);H[...,0,1]=H[...,1,0]=y
    z=t.zeros_like(y)
    return float(mesh.density(I+0*H,H,z,z).mean())
def vertex(mesh):
    # The two gravity polarizations are full metric perturbations, not input source strengths.
    r=np.array([[-3,-2,0,-2],[-3,2,0,2],[2,1,1,-1],[2,-1,-1,-1]],float)
    iq=-r.sum(0);third=r.sum(0)-r
    def freq(x):
        a=np.asarray(x)*mesh.a
        return symbols(a,mesh.n,mesh.w)[0] if mesh.w>0 else 2*np.sin(a/2)/mesh.a
    n=mesh.n
    x=t.arange(n)*mesh.a
    grid=t.stack(t.meshgrid(x,x,x,indexing='ij'),-1)
    def leg(k,shift=0):
        x=t.tensor([int(bool(shift&b(i))) for i in range(3)])*.5*mesh.a
        return t.cos((grid+x)@t.tensor(k))
    gzero=t.zeros(n,n,n,3,3)
    eps=t.tensor([[[1.,0.,0.],[0.,-1.,0.],[0.,0.,0.]],
                  [[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]]])/math.sqrt(2.)
    TT=tensor9(lambda i,j:leg(iq[1:],pos(i,j)))*eps[:,None,None,None]
    def response(y):
        gc.collect()
        f=gzero.clone().requires_grad_(True)
        g=I+.5*(f+T(f))
        h=mesh.density(g,gzero,y,0*y).mean()
        dh=t.autograd.grad(h,f)[0]
        return (TT*dh).sum((1,2,3,4,5)).detach().numpy()
    out=[]
    for j in range(4):
        a=leg(r[j,1:]);b0=leg(third[j,1:])
        out.append(-4*(response(a+b0)-response(a-b0)))
        if time.perf_counter()-t0>260:raise TimeoutError()
    den=1+(freq(third[:,1:])**2).sum(1)-third[:,0]**2
    src=-(np.array(out).T/den).sum(1)
    w=np.sqrt(1+(freq(r[:,1:])**2).sum(1))
    diff=float(w[0]+w[1]-w[2]-w[3]-np.linalg.norm(freq(iq[1:])))
    return [np.array(out).tolist(),den.tolist(),src.tolist(),diff]
if __name__=='__main__':
    if Path('survive.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    print('SURVIVE',os.getpid(),flush=True)
    rows=[]
    for w,c in ((2,False),(2,True),(0,False)):
        m=Mesh(12,w,collapse=c)
        F=free(m);e=boundary(m)
        print('CHECK',w,c,F,e,flush=True)
        if not c:assert F[2]<1e-9 and abs(e-4)<1e-10
        else:assert F[2]>.01 and abs(e)<1.e-12
        rows.append([w,c,F,e])
    channels=[]
    for n,w in ((12,0),(12,2),(20,4)):
        s=vertex(Mesh(n,w));channels.append([n,w,*s])
        print('SOURCE',n,w,s[-2:],flush=True)
    last=channels[-1]
    assert peak(np.array(last[-2])-np.array([-12/5,2/3])/math.sqrt(2))<1.e-9
    assert abs(last[-1])<1.e-12
    save('survive',dict(free=rows,free_columns=['band','collapse','quadratic','edge'],
        quadratic_columns=['measured','independent','error','linear_abs'],sources=channels,
        source_columns=['n','band','metric_legs','denominators','driven_coefficients','detuning'],
        torch=str(t.__version__)),('stencil.py','pathmesh.py','corner.py','link_core.py'))
