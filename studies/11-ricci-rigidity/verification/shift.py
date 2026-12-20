"""3D off-shell bracket. Compare direct and exactly canonical lattice shifts.
Finite differences are used for the Hamiltonian. The target uses Fourier derivatives.
"""
from fd import *
import torch as t
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
def T(x):return x.transpose(-1,-2)
def tr(x):return x.diagonal(dim1=-1,dim2=-2).sum(-1)
def max0(x):return float(x.detach().abs().max())
def test(n):
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    a=2*math.pi/n
    x,y,z=t.meshgrid(*(t.arange(n)*a for _ in range(3)),indexing='ij')
    c=t.cos;s=t.sin
    def v(x,y,z):return t.stack((x,y,z),-1)
    def sym(a,b,c,d,e,f):return t.stack([v(a,f,e),v(f,b,d),v(e,d,c)],-2)
    g=t.eye(3)+.1*sym(s(x+y),c(x)+.5*c(y-z),c(x)+s(y),s(x-z),.6*c(x+y),.4*c(z-y))
    pi=.22*sym(c(z),s(x)-.4*s(z),c(y-z)+s(x),.5*s(x+y),.7*c(z+y),s(x-z))
    assert t.linalg.eigvalsh(g).min()>.3
    N=.8+.07*s(y-z)+.11*c(z)
    M=.7+.21*s(x)+.12*c(y)-.1*s(y+z)
    def D(f,i):
        return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    def spectral(f,i):
        k=t.fft.fftfreq(n,1/n);k[n//2]=0
        shape=[1]*f.ndim;shape[i]=n
        return t.fft.ifft(t.fft.fft(f,dim=i)*(1j*k.reshape(shape)),dim=i).real
    def ref():
        w=v(*(N*spectral(M,i)-M*spectral(N,i) for i in range(3)))
        V=(t.linalg.inv(g)@w[...,None]).squeeze(-1)
        lie=sum(V[...,i,None,None]*spectral(g,i) for i in range(3))
        J=t.stack([spectral(V,i) for i in range(3)],-1)
        return float((pi*(lie+T(J)@g+g@J)).sum((-2,-1)).mean())
    def R(m):
        gi=t.linalg.inv(m)
        d=t.stack([D(m,i) for i in range(3)],-3)
        low=.5*(d.swapaxes(-3,-2)+t.movedim(d,-3,-1)-d)
        G=t.einsum('...ab,...bij->...aij',gi,low)
        b=t.einsum('...aai->...i',G)
        r=sum(D(G[...,i,:,:],i) for i in range(3))-t.stack([D(b,i) for i in range(3)],-1)
        r+=t.einsum('...a,...aij->...ij',b,G)-t.einsum('...aib,...bja->...ij',G,G)
        return .5*(r+T(r))
    def calc(variant,p0):
        g0=g.detach().requires_grad_()
        p=p0.detach().requires_grad_()
        m=(g0+T(g0))/2
        vol=t.linalg.det(m).sqrt()
        ri=R(m);gi=t.linalg.inv(m);r=tr(gi@ri)
        direct=vol[...,None,None]*(r[...,None,None]*gi-2*gi@ri@gi)
        if variant=='grad':
            increment=t.autograd.grad(2*(vol*r).sum(),g0,create_graph=True)[0]
        elif variant=='formula':
            increment=direct
        elif variant=='bad':
            increment=direct+(r*vol)[...,None,None]*gi
        else:increment=0*direct
        p2=(p+T(p))/2+.31*increment
        A=m@p2
        energy=(tr(A@A)-.5*tr(A)**2)/vol-vol*r
        X,Y=t.autograd.grad((N*energy).sum(),(g0,p),retain_graph=True)
        W,Z=t.autograd.grad((M*energy).sum(),(g0,p))
        ans=float((X*Z-Y*W).sum((-2,-1)).mean())
        return ans,p2.detach(),max0(increment-direct),max0((p0@m)@(gi@ri)-(gi@ri)@(p0@m))
    base=calc('none',pi)[0]
    corr,p2,dev,comm=calc('grad',pi)
    canonical=calc('none',p2)[0]
    app=calc('formula',pi)[0]
    bad=calc('bad',pi)[0]
    goal=ref()
    assert abs(canonical-corr)<1.e-9 and comm>1.e-4
    return [n,goal,base,corr,app,bad,abs(base-goal),abs(corr-goal),abs(app-goal),
            abs(bad-goal),abs(canonical-corr),dev,comm]
if __name__=='__main__':
    if Path('shift.json').exists():raise FileExistsError('Use fresh directory')
    print('SHIFT',os.getpid(),flush=True)
    rows=[]
    for n in [8,12,16,24,32]:
        a=test(n);rows.append(a)
        print('BOX',n,*['%.4g'%v for v in a[6:11]],flush=True)
    save('shift',dict(torch=str(t.__version__),rows=rows,
        columns=['n','target','unshifted','canonical','direct','wrong','e0','e_can','e_dir','e_wrong',
                 'hessian_cancel','grad_vs_formula','noncommutation']))
