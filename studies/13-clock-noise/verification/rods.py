"""Four periodic real reference fields on the whole 3-torus.
Classical coefficients of short-time visibility, not a full quantum state.
"""
from fd import *
import torch as t
import gc
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
I=t.eye(3)
def T(x):return x.transpose(-1,-2)
def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def mx(x):return float(x.detach().abs().max())
def run(n):
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    a=2*math.pi/n
    def D(f,i):
        return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    def grad(f):return t.stack([D(f,i) for i in range(3)],-1)
    def geometry(g):
        gi=t.linalg.inv(g)
        d=t.stack([D(g,i) for i in range(3)],-3)
        low=.5*(d.swapaxes(-3,-2)+t.movedim(d,-3,-1)-d)
        G=t.einsum('...ab,...bij->...aij',gi,low)
        b=t.einsum('...aai->...i',G)
        r=sum(D(G[...,i,:,:],i) for i in range(3))-grad(b)
        r=r+t.einsum('...a,...aij->...ij',b,G)-t.einsum('...aib,...bja->...ij',G,G)
        R=gi@(.5*(r+T(r)))
        return G,tr(R)[...,None,None]*I-2*R
    def F(P,S,style):
        if style==2:
            q=I-2*S
            assert float(t.linalg.det(q).detach().min())>.8
            return t.linalg.det(q).sqrt()*tr(t.linalg.solve(q,P))
        b=P+(.31*S if style else 0.)
        return tr(b@b)-.5*tr(b)**2-tr(S)-3.
    x,y,z=t.meshgrid(*(a*t.arange(n) for _ in range(3)),indexing='ij')
    s=t.sin;c=t.cos
    def m(i,j):return t.outer(I[i],I[j])+t.outer(I[j],I[i])
    X=m(1,2);Y=m(2,0);Z=m(0,1)
    g=I+.02*(c(x)[...,None,None]*X+.4*s(y+z)[...,None,None]*Y+.32*c(y-z)[...,None,None]*Z)
    v=t.linalg.det(g).sqrt()
    pi=v[...,None,None]*(-t.linalg.inv(g)+.7*X+.13*Y)
    P=pi@g/v[...,None,None]
    G,S=geometry(g)
    flux=2*(sum(D(P[...,i,:],i) for i in range(3))+
         t.einsum('...iik,...kj->...j',G,P)-t.einsum('...kij,...ik->...j',G,P))
    def fields(a,b,c,d):return t.stack((a,b,c,d),-1)
    phi=.18*fields((2+c(z))*c(x),(2+c(z))*s(x),(2+s(z))*c(y),(2+s(z))*s(y))
    normal=fields(c(z)*c(x),c(z)*s(x),s(z)*c(y),s(z)*s(y))
    L=grad(phi);B=T(L)@L
    eig=float(t.linalg.eigvalsh(B).min())
    assert eig>.02 and mx(T(L)@normal[...,None])<1.e-11
    tang=(L@t.linalg.solve(B,flux[...,None])).squeeze(-1)
    def probe(style):
        gap=-2*F(P,S,style)-tr(t.linalg.solve(g,B))-(tang*tang).sum(-1)
        assert float(gap.min())>0
        u=tang+gap.sqrt()[...,None]*normal
        err=mx((T(L)@u[...,None]).squeeze(-1)-flux)
        args=[q.detach().requires_grad_() for q in (g,phi,pi,u*v[...,None])]
        g0,f0,p0,y0=args
        d=.5*(g0+T(g0));p=.5*(p0+T(p0))
        vol=t.linalg.det(d).sqrt()
        H=grad(f0)
        C=vol*(F(p@d/vol[...,None,None],geometry(d)[1],style)+
           .5*tr(t.linalg.solve(d,T(H)@H)))+.5*(y0*y0).sum(-1)/vol
        err=max(err,mx(C))
        assert err<1.e-10
        t1=t.autograd.grad((c(x)*C).sum(),args,retain_graph=True)
        t2=t.autograd.grad(C.sum(),args)
        h=sum((t1[i]*t2[i+2]-t2[i]*t1[i+2]).sum() for i in (0,1))/n**3
        return [float(h),float(gap.min()),err]
    rows=[probe(s) for s in range(3)]
    nc=mx(P@S-S@P)
    assert nc>1.e-3
    print('GRID',n,*['%.7g'%q[0] for q in rows],nc,flush=True)
    return [n,eig,nc,*rows]
if __name__=='__main__':
    if Path('rods.json').exists():raise FileExistsError('Fresh folder')
    print('RODS',os.getpid(),flush=True)
    rows=[]
    for n in (8,12,16,24,32):
        rows.append(run(n));gc.collect()
    assert min(abs(rows[-1][-1][0]),abs(rows[-2][-1][0]))>.01
    assert max(abs(q[0]) for q in rows[-1][3:5])<.001
    save('rods',dict(columns=['n','gram_min','noncomm','ordinary','shifted','affine'],
        probes=['bracket','minimum_slack','residual'],rows=rows,torch=str(t.__version__)))
