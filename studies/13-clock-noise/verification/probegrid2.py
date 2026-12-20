"""The original staggered corner Hamiltonian with four real periodic rods.
The pointwise momentum constraint uses a consistent collocated diagnostic,
not a claim of exact first-class closure at finite spacing.
"""
from corner import *
import gc
def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def mx(x):return float(x.detach().abs().max())
def average(v):return float(v.detach().mean())
def grid(n):
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    a=2*math.pi/n
    def D(f,i):return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    def grad(f):return t.stack([D(f,i) for i in range(3)],-1)
    def val(x,y,z):
        c=t.cos;s=t.sin
        def H(i,j):return t.outer(I[i],I[j])+t.outer(I[j],I[i])
        X=H(1,2);Y=H(2,0);Z=H(0,1)
        g=I+.022*(c(x)[...,None,None]*X+.46*s(y+z)[...,None,None]*Y+.33*c(y-z)[...,None,None]*Z)
        p=(-1+.04*c(x))[...,None,None]*I+.14*X+.04*Y+.025*s(x-z)[...,None,None]*Z
        return g,p
    x,y,z=t.meshgrid(*(a*t.arange(n) for _ in range(3)),indexing='ij')
    def field(i,j,use):
        args=[v+(.5*a if pos(i,j)&b(r) else 0.) for r,v in enumerate([x,y,z])]
        return val(*args)[use][...,i,j]
    g=tensor9(lambda i,j:field(i,j,0))
    p=tensor9(lambda i,j:field(i,j,1))
    g0,p0=val(x,y,z)
    # Lowered momentum density from varying the Lie generator on a periodic box.
    J=t.stack([2*sum(D((p0@g0)[...,i,j],i) for i in range(3))-
               (p0*D(g0,j)).sum((-1,-2)) for j in range(3)],-1)
    phi=.2*t.stack(((2+t.cos(z))*t.cos(x),(2+t.cos(z))*t.sin(x),
                    (2+t.sin(z))*t.cos(y),(2+t.sin(z))*t.sin(y)),-1)
    L=grad(phi)
    normal=t.stack((t.cos(z)*t.cos(x),t.cos(z)*t.sin(x),
                    t.sin(z)*t.cos(y),t.sin(z)*t.sin(y)),-1)
    tang=(L@t.linalg.solve(T(L)@L,J[...,None])).squeeze(-1)
    # Projection of the independent continuum shift in the same coordinates.
    X=t.linalg.solve(g0,v3(t.sin(x),x*0,x*0)[...,None]).squeeze(-1)
    wrong=2*average((J*X).sum(-1))
    def quantities(g,p,f,sign):
        z=t.zeros_like(f[...,0])
        H=density(g,p,z,z,a,sign)
        gram=corners(g,0)
        v=det(gram).sqrt()
        h=H-6*v.mean(0)
        A=(1/v).mean(0)
        raw=t.stack([dx(f,0,i,a) for i in range(3)],-1)
        S=t.stack([t.stack([corner(raw[...,i],b(i),s) for i in range(3)],-1) for s in range(8)],0)
        potential=.5*(v*tr(t.linalg.inv(gram)@(T(S)@S))).mean(0)
        return h+potential,A
    def calc(sign):
        H,A=quantities(g,p,phi,sign)
        gap=-2*H/A-(tang*tang).sum(-1)
        assert float(gap.min())>0
        u=tang+normal*gap.sqrt()[...,None]
        init=mx((T(L)@u[...,None]).squeeze(-1)-J)
        args=[q.detach().requires_grad_() for q in (g,phi,p,u)]
        V,F,Y,W=args
        h,alpha=quantities((V+T(V))/2,(Y+T(Y))/2,F,sign)
        C=h+.5*alpha*(W**2).sum(-1)
        init=max(init,mx(C));assert init<1.e-10
        def slope(N):
            a,b,c,d=t.autograd.grad((N*C).sum(),args,retain_graph=True)
            return t.cat([q.flatten() for q in (a,b,c,d)])/math.sqrt(n**3)
        U=slope(t.cos(x));Z=slope(1.)
        p2=len(U)//2
        val=float(U[:p2]@Z[p2:]-Z[:p2]@U[p2:])
        basic=float((U@U+Z@Z)/2)
        # For two probes det(Gram + i B) recovers the reduced symplectic area.
        # The infimum equals |val|. Use a positive regularization as an upper bound.
        legs=np.stack((U.numpy(),Z.numpy()))
        Q,_=np.linalg.qr((legs[:,:p2]+1j*legs[:,p2:]).T)
        base=np.block([[Q.real,-Q.imag],[Q.imag,Q.real]])
        A0=legs@base
        J0=np.kron(np.array([[0,1],[-1,0]]),np.eye(2))
        assert abs((A0@J0@A0.T)[0,1]-val)<1.e-10
        V=A0.T@A0+1e-8*np.eye(4)
        e,R=np.linalg.eigh(V);root=(R*np.sqrt(e))@R.T
        upper=float(np.linalg.svd(root@J0@root,compute_uv=False).sum()/2)
        assert upper>abs(val)-1.e-9
        return [val,basic,upper,init,float(gap.min())]
    good=calc(-1)
    gc.collect()
    bad=calc(1)
    print('CNR',n,*['%.7g'%u for u in (good[0],bad[0],wrong)],flush=True)
    return [n,good,bad,wrong]
if __name__=='__main__':
    if Path('probegrid2.json').exists():raise FileExistsError('Fresh directory')
    print('GRIDTEST',os.getpid(),flush=True)
    out=[]
    for n in (8,12,16,20,24):
        r=grid(n);out.append(r);gc.collect()
    # Record the measured errors even if the requested comparison fails.
    satisfied=abs(r[1][0])<abs(out[-2][1][0]) and abs(r[2][0]-r[3])<abs(r[3])*.1
    save('probegrid2',dict(volume_constant=-6,satisfied=satisfied,torch=str(t.__version__),rows=out,columns=['n','opposite','same','wrong_target'],
         subcolumns=['signed_bracket','round_packet','upper','initial','slack']),('corner.py','link_core.py'))
