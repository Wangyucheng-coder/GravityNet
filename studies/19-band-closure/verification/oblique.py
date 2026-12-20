"""Full three-axis nonlinear time evolution in a translation-invariant subspace.
No analytic time waveform is used in rhs. Coordinates on the box have period 2*pi.
"""
from pathmesh import *
from scipy.special import j0,j1
ell=np.array([1,2,3])
k=math.sqrt(14)
direction=t.tensor(ell/k)
long=t.outer(direction,direction)
e1=t.tensor([2.,-1.,0.])/math.sqrt(5);e2=cross(direction,e1)
trans1=t.outer(e1,e1);trans2=t.outer(e2,e2)
class Wave(Mesh):
    def __init__(self,n,w,rotation=False):
        self.n=n;self.w=w;self.a=2*math.pi/n;self.rotation=rotation
        self.S={};self.R={};self.U={}
        ix=np.arange(n)
        def mat(z):
            m=np.fft.ifft(z)
            assert peak(m.imag)<1e-10
            return t.tensor(m.real[(ix[:,None]-ix[None,:])%n])
        for j in range(3):
            # Keep the actual subgrid phase even if the 1D wave harmonic folds.
            a=ell[j]*2*math.pi*np.fft.fftfreq(n)
            if w>0:d,A,Q,_=symbols(a,n,w)
            else:d=2*np.sin(a/2)/self.a;A=np.cos(a/2);Q=1j*np.sin(a/2)
            for src in (0,1):
                ph=np.exp(1j*(.5-src)*a)
                self.S[j,src]=mat(A*ph)
                self.R[j,src]=mat(1j*d*ph)
            self.U[j]=t.stack([mat((A+(1-2*int(bool(s&b(j))))*Q)*np.exp(-.5j*a)) for s in range(8)])
    def diff(self,f,p,i):return self.R[i,int(bool(p&b(i)))]@f
    def sample(self,f,p,s=0):
        for j in range(3):
            if (p^s)&b(j):f=self.S[j,int(bool(p&b(j)))]@f
        return f
    def align(self,f,p):
        z=f[None,:].expand(8,-1)
        for i in range(3):
            if p&b(i):z=t.bmm(self.U[i],z[...,None])[...,0]
        return z
def exact(n,time0,case,offset=0.):
    def state(p):
        t1=time0
        shift=sum(ell[i] for i in range(3) if p&b(i))*.5
        phase=(t.arange(n)+shift)*2*math.pi/n+offset
        if case=='gauge':
            F=1+.24*t.sin(phase-k*(t1-1))
            dF=-.24*k*t.cos(phase-k*(t1-1))
            C=F*0+1;D=C;dC=F*0;dD=dC
        else:
            U=.52*j0(k*t1);V=.52*k*j1(k*t1)
            P=U*t.cos(phase);dP=-V*t.cos(phase)
            l=.5*t1**2*(k*k*U*U+V*V)-t1*U*V*t.cos(phase)**2
            dl=t1*(V*V*t.cos(phase)**2+k*k*U*U*t.sin(phase)**2)
            F=t.exp(.5*l)/math.sqrt(t1)
            dF=F*(.5*dl-.5/t1)
            C=t1*t.exp(P);D=t1*t.exp(-P)
            dC=C*(1/t1+dP);dD=D*(1/t1-dP)
        def form(f,u,v):
            return f[:,None,None]*long+u[:,None,None]*trans1+v[:,None,None]*trans2
        g=form(F,C,D);inv=form(1/F,1/C,1/D)
        extr=form(dF,dC,dD)/(2*F.sqrt()[:,None,None])
        tr=(extr*inv).sum((-2,-1))
        pi=.5*(F*C*D).sqrt()[:,None,None]*(inv@extr@inv-tr[:,None,None]*inv)
        return g,pi
    values={p:state(p) for p in (0,3,5,6)}
    return t.stack([tensor9(lambda i,j:values[pos(i,j)][a][...,i,j]) for a in (0,1)])
def rhs(mesh,Y):
    if time.perf_counter()-t0>505:raise TimeoutError()
    Z=Y.detach().requires_grad_(True)
    g,p=.5*(Z+T(Z))
    inv=invT(mesh.collocate(g))
    N=(direction@inv@direction)**(-.5)
    zero=g[...,0,0]*0
    H=mesh.density(g,p,zero,zero)
    a,c=t.autograd.grad((N*H).sum(),Z)[0]
    return t.stack([c,-a]).detach(),mx(H)
def compare():
    n=12
    f=exact(n,1.,'curved',.315)
    local,R=rhs(Wave(n,2),f)
    axes=t.stack(t.meshgrid(*(t.arange(n) for _ in range(3)),indexing='ij'),-1)
    label=(axes@t.tensor(ell))%n
    full,r=rhs(Mesh(n,2),f[:,label])
    error=mx(full-local[:,label])
    assert error<1.e-9 and abs(r-R)<1.e-9
    return error
def run(n,w,m,case,rotate=False):
    a=Wave(n,w,rotate)
    q=exact(n,1.,case)
    step=.25/m
    u=.0001
    ref=(8*(exact(n,1+u,case)-exact(n,1-u,case))-
             (exact(n,1+2*u,case)-exact(n,1-2*u,case)))/(12*u)
    init=rhs(a,q);gap=mx(init[0]-ref)
    ranges=0.
    for j in range(m):
        k1,v=rhs(a,q)
        k2=rhs(a,q+.5*step*k1)[0]
        k3=rhs(a,q+.5*step*k2)[0]
        k4=rhs(a,q+step*k3)[0]
        q=q+step/6*(k1+2*k2+2*k3+k4)
        ranges=max(ranges,v)
    err=q-exact(n,1.25,case)
    end=rhs(a,q)[1]
    assert t.isfinite(q).all()
    print('TIME',case,n,w,m,*['%.4g'%z for z in (mx(err[0]),mx(err[1]),end)],flush=True)
    return [n,w,m,rotate,gap,init[1],mx(err[0]),mx(err[1]),end,max(end,ranges)]
if __name__=='__main__':
    if Path('oblique.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('OBLIQUE',os.getpid(),flush=True)
    equal=compare();print('FULL',equal,flush=True)
    cases={}
    for case in ('gauge','curved'):
        cases[case]=[run(n,w,m,case,rot) for n,w,m,rot in (
            (24,0,16,True),(24,0,16,False),(24,5,16,False),(40,7,24,False),
            (64,10,32,False),(64,10,64,False))]
    save('oblique',dict(cases=cases,full_check=equal,columns=['n','band','steps','cayley',
           'rhs_error','initial_constraint','metric_error','pi_error','final_constraint',
           'sampled_constraint'],torch=str(t.__version__)),('stencil.py','pathmesh.py','corner.py','link_core.py'))
