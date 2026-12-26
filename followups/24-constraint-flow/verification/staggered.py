"""Staggered completion: same polynomial principal data, repaired flat Hessian."""
from adm_flow import Flow, largest, initial, rk4, record, metric, torch, np
from polynomial_adm import data as bracket_data

axes = (0,1,2)
pairs = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]


def pack(a, double=False):
    return torch.stack([a[...,i,j]*(2 if i != j and double else 1) for i,j in pairs], -1)


def fourier(x):
    return torch.fft.fftn(x, dim=axes)


def real_space(x):
    return torch.fft.ifftn(x, dim=axes).real


def staggered_symbols(n,r):
    # U(x)=integral_0^1 V(x*z*z)dz, V(x)=(1-x)^(-1/2).
    theta = 2*np.pi*np.fft.fftfreq(n)
    x = np.sin(theta/2)**2
    u, w = np.polynomial.legendre.leggauss(96)
    z, w = (u+1)/2, w/2
    def newton(t, weights):
        v, prod = np.zeros_like(x), np.ones_like(x)
        term = weights.copy()
        for node in x[:r+1]:
            term = term/(1-t*node)
            v += term.sum()*prod
            prod = prod*(x-node)
            term *= t
        return v
    y = np.sin(np.pi*z/2)**2
    b = np.cos(theta/2)*newton(y,w)
    delta = (n/np.pi)*np.sin(theta/2)*newton(y[:,None]*z[None,:]**2,w[:,None]*w[None,:])
    k = np.fft.fftfreq(n)*n
    assert np.max(abs(delta[:r+1]-k[:r+1])) < 1e-10
    assert np.max(abs(b[:r+1]-1)) < 1e-10
    assert np.all(abs(delta) >= 2/np.pi*abs(k)-1e-10) and np.max(abs(b))<1+1e-10
    if n%2 == 0:
        b[n//2]=0.
    return theta,delta,b


class Native:
    def __init__(self,n,r):
        self.n, self.r = n,r
        self.collocated = Flow(n,r,False)
        theta,self.delta,self.b = staggered_symbols(n,r)
        self.modes = {}
        def mesh(a):
            return torch.tensor(np.stack(np.meshgrid(a,a,a,indexing="ij"),-1))
        for name, k in (("native",self.delta),("vertex",self.collocated.dk)):
            wave = mesh(k)
            self.modes[name] = (wave,(wave**2).sum(-1),wave[..., :, None]*wave[...,None,:])
        # Multiplier of a half-grid offset acting on storage-index Fourier data.
        def lift(v):
            return torch.stack([v[...,i]*v[...,j] if i!=j else torch.ones_like(v[...,i])
                                for i,j in pairs]+[torch.ones_like(v[...,0])]*2, -1)
        self.shift = torch.exp(.5j*mesh(theta))
        self.phase = lift(self.shift)
        self.av = mesh(self.b)
        self.smooth = lift(self.av)

    def sample(self, x, vector=False):
        return real_space(fourier(x)*(self.shift if vector else self.phase))

    def value(self, x, vector=False):
        op = self.av*self.shift.conj() if vector else self.smooth*self.phase.conj()
        return real_space(fourier(x)*op)

    def linear(self, qk, pk, mode):
        # qk, pk are physical Fourier coefficients, before multiplication by
        # the storage phases. The output consists of C1, D1 and Hessian times z.
        wave, w2, kk = self.modes[mode]
        h = metric(qk[...,:6])
        pi = metric(pk[...,:6],momentum=True)
        tr = lambda a: torch.einsum("...ii->...",a)
        ident = torch.eye(3)
        dot = lambda a:(a*wave[...,None,:]).sum(-1)
        t = tr(h)
        hd = dot(h)
        r1 = w2*t-(hd*wave).sum(-1)
        u = hd[..., :,None]*wave[...,None,:]
        ric = .5*(w2[...,None,None]*h+kk*t[...,None,None]-u-u.transpose(-1,-2))
        grad = ric-3*r1[...,None,None]*ident-2.5*t[...,None,None]*(w2[...,None,None]*ident-kk)
        gx = torch.cat((pack(grad,True), w2[...,None]*qk[...,6:]),-1)
        gp = torch.cat((pack(2*pi-tr(pi)[...,None,None]*ident), pk[...,6:]),-1)
        return -r1,-2j*dot(pi),gx,gp

    def fields(self,q,p):
        z = q-torch.tensor([1.,1.,1.,0.,0.,0.,0.,0.])
        qn,pn = (fourier(x)*self.phase.conj() for x in (z,p))
        qc,pc = self.smooth*qn,self.smooth*pn
        pv = real_space(pc)
        qv = real_space(qc)+torch.tensor([1.,1.,1.,0.,0.,0.,0.,0.])
        cn,dn,qn1,pn1 = self.linear(qn,pn,"native")
        cc,dc,qc1,pc1 = self.linear(qc,pc,"vertex")
        delta_q = real_space((qn1-self.smooth*qc1)*self.phase)
        delta_p = real_space((pn1-self.smooth*pc1)*self.phase)
        pair = self.value(z*delta_q+p*delta_p).sum(-1)/2
        c = self.collocated.c(qv,pv)+real_space(cn-cc)+pair
        rest_d = self.collocated.densities(qv,pv)
        d = real_space(self.shift*(dn+self.av*(fourier(rest_d)-dc)))
        return torch.cat((c[...,None],d),-1)

    def rhs(self,q,p,lapse,shift):
        q,p = q.detach().requires_grad_(),p.detach().requires_grad_()
        fields = self.fields(q,p)
        h = (lapse*fields[...,0]+(shift*fields[...,1:]).sum(-1)).mean()
        a,b = torch.autograd.grad(h,(q,p))
        return b*self.n**3,-a*self.n**3

    def clock(self,q,p):
        mask = torch.tensor([1.,1.,1.,1.,1.,1.,0.,1.])
        u = self.fields(q*mask,p*mask)
        d0 = self.value(u[...,1:],True)
        g = metric(self.value(q)[...,:6])
        d = torch.linalg.det(g)
        t = (d0*torch.linalg.solve(g,d0[...,None]).squeeze(-1)).sum(-1)
        c0 = u[...,0]/d**2.5
        return torch.sqrt(torch.sqrt(d)*(-c0+torch.sqrt(c0**2-t)))

    def read(self,q,p,lapse):
        f = self.fields(q,p)
        a,b = q.detach().requires_grad_(),p.detach().requires_grad_()
        h = self.clock(a,b)
        dh = torch.autograd.grad((lapse*h).mean(),(a,b))
        _, bracket = torch.autograd.functional.jvp(self.clock,(q,p),
                          (dh[1]*self.n**3,-dh[0]*self.n**3))
        assert torch.isfinite(h).all()
        return dict(C=largest(f[...,0]),D=largest(f[...,1:]),clock_error=largest(h-p[...,6]),
                    clock_bracket=largest(bracket), min_clock=float(h.min().detach()))


def linear_check(n,r):
    f = Native(n,r)
    rng = np.random.default_rng(22129)
    shape=(n,n,n,8)
    q = torch.zeros(shape)
    q[...,:3]=1.
    p = torch.zeros_like(q)
    z,m = [torch.tensor(rng.normal(size=shape)) for _ in range(2)]
    physical = lambda x: fourier(x)*f.phase.conj()
    def h(a,b):
        return f.fields(a,b)[...,0].sum()
    def rates(dq,dp):
        _, ab = torch.autograd.functional.hvp(h,(q,p),(dq,dp))
        return ab[1],-ab[0]
    zdot,mdot = rates(z,m)
    c,d,grad_q,grad_p = f.linear(physical(z), physical(m), "native")
    cd,dd,_,_ = f.linear(physical(zdot), physical(mdot), "native")
    wave = f.modes["native"][0]
    err_c = largest(real_space(cd-1j*(wave*d).sum(-1)))
    err_d = largest(real_space((dd-5j*wave*c[...,None])*f.shift))
    err_h = max(largest(zdot-real_space(grad_p*f.phase)),largest(mdot+real_space(grad_q*f.phase)))
    # Also test the *actual* point densities differentiated at the flat state.
    _, ci = torch.autograd.functional.jvp(f.fields,(q,p),(z,m))
    err_l = max(largest(ci[...,0]-real_space(c)),largest(ci[...,1:]-real_space(d*f.shift)))
    ky = torch.arange(n,dtype=torch.int64)
    alternate = (1.-2*(ky%2).double())[:,None,None]
    evs=[]
    for offdiag in (False,True):
        v = torch.zeros_like(q)
        if offdiag:
            v[...,5]=alternate
        else:
            v[...,1]=alternate
            v[...,2]=-alternate
        _, w = rates(v,p)
        accel,_ = rates(torch.zeros_like(q),w)
        evs.append(-float((accel*v).sum()/(v*v).sum()))
    target = float(f.delta[n//2]**2)
    assert max(err_c,err_d,err_h,err_l)<1e-8 and max(abs(v-target) for v in evs)<1e-8
    return dict(n=n,r=r,linear_C_propagation=err_c,linear_D_propagation=err_d,
                full_hessian_error=err_h,linearization_error=err_l,
                nyquist_tensors=evs,nyquist_prediction=target)


def brackets():
    n,r=23,10
    f=Native(n,r)
    q,p,a,b,x,y=bracket_data(n,919117)
    m=f.collocated
    # Independently evaluate continuum targets using the original collocated formulas.
    from polynomial_adm import adjdet
    adj,d=adjdet(metric(q[...,:6]))
    flow=m.densities(q,p)
    nx=a[...,None]*m.grad(b)-b[...,None]*m.grad(a)
    w=d[...,None]**4*torch.einsum('...ij,...j->...i',adj,nx)
    dx=m.grad(x)
    drag=(x*m.grad(a)).sum(-1)-5*a*torch.einsum('...ii->...',dx)
    rel=torch.einsum('...j,...ji->...i',x,m.grad(y))-torch.einsum('...j,...ji->...i',y,dx)
    target=torch.stack(((flow*w).sum(-1).mean(),(m.c(q,p)*drag).mean(),(rel*flow).sum(-1).mean())).detach()
    q,p=f.sample(q.detach()).requires_grad_(),f.sample(p.detach()).requires_grad_()
    x,y=f.sample(x,True),f.sample(y,True)
    def pair(u):
        return torch.autograd.grad(u.mean(), (q,p))
    ca=pair(a*f.fields(q,p)[...,0])
    cb=pair(b*f.fields(q,p)[...,0])
    da=pair((x*f.fields(q,p)[...,1:]).sum(-1))
    db=pair((y*f.fields(q,p)[...,1:]).sum(-1))
    def bracket(l,v):
        return (l[0]*v[1]-l[1]*v[0]).sum()*n**3
    out = torch.stack((bracket(ca,cb),bracket(da,ca),bracket(da,db)))
    assert largest(out-target)<1e-10
    return dict(n=n,r=r,seed=919117,target=target.tolist(),actual=out.tolist(),
                residual=(out-target).tolist(),order=['CC','DC','DD'])


def evolve(n,r,steps):
    f=Native(n,r)
    state,lapse,x=initial(n)
    y=tuple(f.sample(v) for v in state)
    shift=f.sample(x,True)
    start=largest(f.fields(*y))
    final=rk4(f,y,lapse,shift,.16,steps)
    end=f.read(*final,lapse)
    return dict(n=n,r=r,steps=steps,initial=start,**end),final


def test():
    lin = [linear_check(n,r) for n,r in [(8,1),(12,2),(14,5)]]
    bulk = brackets()
    runs=[]
    for n,r in [(9,1),(13,3),(17,3),(17,5),(17,7)]:
        row,y=evolve(n,r,16)
        runs.append(row)
        print('flow',n,r,row,flush=True)
    end,fine=evolve(17,7,32)
    return dict(linear_tests=lin,low_band=bulk,trajectories=runs,
                doubled_steps=end,step_difference=max(largest(a-b) for a,b in zip(y,fine)))


if __name__ == '__main__':
    record("staggered",test)
