"""Nonlinear adaptive completion in the x-dependent sector of the 3D system."""
from adm_flow import Flow, metric, rk4, largest, record, np, torch
from staggered import staggered_symbols


def adj(x):
    return x.transpose(-1,-2).conj()


def mv(a,b):
    return (a @ b[...,None])[...,0]


def fourier(a):
    return torch.fft.fft(a,dim=0,norm='forward')


def reverse(y):
    return torch.fft.ifft(y,dim=0,norm='forward').real


def tr(a):
    return torch.einsum('...ii->...',a)


def make_frames(g):
    e=torch.linalg.cholesky(g).transpose(-1,-2)
    mu=torch.diagonal(e,dim1=-1,dim2=-2).prod(-1)
    rev=torch.linalg.inv(e)
    lift=metric(torch.eye(6))
    dual=metric(torch.eye(6),momentum=True)
    q=torch.einsum('aij,nbij->nab',dual,adj(rev)[:,None] @ lift @ rev[:,None])
    p=torch.einsum('aij,nbij->nab',lift,e[:,None] @ dual @ adj(e)[:,None])/mu[:,None,None]
    return e,mu,adj(rev),q,p


class Adaptive(Flow):
    def __init__(self,n,r,active=True):
        super().__init__(n,r,False)
        theta,delta,b=staggered_symbols(n,r)
        self.active=active
        beta=b*(3-b*b)/2
        self.d=torch.tensor(delta*beta)
        self.delta=torch.tensor(delta)
        self.mat=reverse(1j*self.d[:,None]*fourier(torch.eye(n)))
        self.f=torch.tensor(1-b**2)
        low=abs(np.rint(np.fft.fftfreq(n)*n))<=r
        self.f[low]=0
        self.phase=torch.exp(.5j*torch.tensor(theta))
        self.bb=torch.tensor(beta)
        self.bfield=torch.ones((n,3))
        self.bfield[:,0]=self.bb
        self.storage=torch.ones((n,3),dtype=torch.complex128)
        self.storage[:,0]=self.phase
        # Directly construct storage transformations of the shear doublet.
        tq=torch.eye(6,dtype=torch.complex128).expand(n,-1,-1).clone()
        tp=tq.clone()
        u=1-self.bb**2
        B=self.bb/self.phase
        tq[:,3,3],tq[:,4,4]=B,B*(1+u)
        tp[:,4,4],tp[:,3,3]=B,B*(1+u)
        for a in (tq,tp):
            a[:,3,4]=-u/self.phase**2
            a[:,4,3]=u
        ph=torch.ones((n,6),dtype=torch.complex128)
        ph[:,3:5]=self.phase[:,None].conj()
        self.qmap=ph[:,:,None]*adj(tp)
        self.pmap=ph[:,:,None]*adj(tq)
        inv=torch.zeros_like(self.f)
        inv[~low]=1/self.f[~low]
        self.mul=torch.exp(1j*torch.outer(torch.arange(n,dtype=torch.float64),
                                         torch.tensor(theta)))*inv
        self.dual=metric(torch.eye(6),momentum=True)
        self.lift=metric(torch.eye(6))

    def dd(self,a,axis):
        return (self.mat @ a.reshape(self.n,-1)).reshape_as(a) if axis==0 else a*0.

    def hp(self,a):
        return reverse(self.f.reshape((self.n,)+(1,)*(a.ndim-1))*fourier(a))

    def feed(self,a):
        return (self.mul[...,None]*a).sum(1).real

    def differences(self,q,p,g):
        # Every row is a distinct frozen symbol evaluated at the output site.
        # No derivatives are detached; varying the Hamiltonian also varies E(g).
        e,mu,rev,qmap,pmap=make_frames(g)
        fq,fp=fourier(q),fourier(p)
        qmap,pmap=qmap.to(fq.dtype),pmap.to(fq.dtype)
        qw=qmap[:,None]
        pw=pmap[:,None]
        m6=mu[:,None,None]**6
        w1=self.d[None,:,None]*rev[:,None,:,0]
        w2=w1*self.bfield[None]
        # Replace the longitudinal entry to avoid the extra b^2 at the boundary.
        w2=torch.cat((rev[:,None,0,0:1]*self.delta[None,:,None],w2[...,1:]),-1)
        diag=torch.diag_embed(torch.diagonal(e,dim1=-1,dim2=-2))
        b=self.bfield
        drag=adj(diag[:,None]+(e-diag)[:,None]*b[None,:,:,None]*b[None,:,None,:])
        def one(k,a,bmat,transport):
            qh=mv(a,fq[None,:,:6])
            ph=mv(bmat,fp[None,:,:6])
            h=metric(qh)
            pi=metric(ph,momentum=True)
            d2=(k*k).sum(-1)
            kk=k[...,None,:]*k[..., :,None]
            u=(h*k[...,None,:]).sum(-1)
            v=u[..., :,None]*k[...,None,:]
            t=tr(h)
            r=d2*t-(u*k).sum(-1)
            ric=.5*(d2[...,None,None]*h+t[...,None,None]*kk-v-v.transpose(-1,-2))
            grad=ric-3*r[...,None,None]*torch.eye(3)-2.5*t[...,None,None]*(
                    d2[...,None,None]*torch.eye(3)-kk)
            gp=2*pi-tr(pi)[...,None,None]*torch.eye(3)
            vg=mv(adj(a),torch.einsum('aij,nkij->nka',self.lift.to(h.dtype),grad))
            vp=mv(adj(bmat),torch.einsum('aij,nkij->nka',self.dual.to(h.dtype),gp))
            dc=-2j*mv(transport.to(h.dtype),(pi*k[...,None,:]).sum(-1))
            return (-m6*r[...,None],mu[:,None,None]*self.storage[None]*dc,
                    m6*torch.cat((vg,d2[...,None]*fq[None,:,6:]),-1),m6*vp)
        corrected=one(w2,self.qmap[None] @ qw,self.pmap[None] @ pw,drag)
        original=one(w1,qw,pw,self.bfield[None,:,:,None]*adj(e)[:,None])
        return [self.feed(a-b) for a,b in zip(corrected,original)]

    def fields(self,q,p):
        # The other two lattice coordinates are homogeneous.
        c=self.c(q[:,None,None,:],p[:,None,None,:])[:,0,0]
        d=self.densities(q[:,None,None,:],p[:,None,None,:])[:,0,0]
        d=reverse(self.storage*self.bfield*fourier(d))
        if self.active:
            c1,d1,g1,p1=self.differences(q,p,metric(q[:,:6]))
            c=c+self.hp(c1[:,0])+.5*((self.hp(q)*g1).sum(-1)+(self.hp(p)[:,:6]*p1).sum(-1))
            d=d+self.hp(d1)
        return torch.cat((c[:,None],d),-1)

    def rhs(self,q,p,lapse,shift):
        q,p=q.detach().requires_grad_(),p.detach().requires_grad_()
        u=self.fields(q,p)
        a,b=torch.autograd.grad((u[:,0]*lapse+(u[:,1:]*shift).sum(-1)).sum(),(q,p))
        return b,-a


def reference(n,t,shear=1.):
    x=torch.arange(n)*(2*np.pi/n)
    b=1+.15*torch.cos(x+.11)
    l=torch.tensor([[1.,shear,shear],[0.,1.,shear],[0.,0.,1.]])
    chart=l @ torch.diag_embed(torch.stack((b,b**0,b**0),-1))
    inv=torch.linalg.inv(chart)
    m=torch.tensor([-.13,-.11,-.08])
    s=m.sum()
    a2=(1+2*s*t)**((2*m-s)/(2*s))
    g=adj(chart) @ torch.diag(a2) @ chart
    pi=b[:,None,None]*(inv @ torch.diag(m/a2) @ adj(inv))
    p0=torch.sqrt(s*s-2*m @ m)
    z=torch.zeros_like(b)
    q=torch.cat((torch.einsum("kij,nij->nk",metric(torch.eye(6),momentum=True),g),
                 torch.stack((z+p0*torch.log(1+2*s*t)/(2*s),z),-1)),-1)
    p=torch.cat((torch.einsum("kij,nij->nk",metric(torch.eye(6)),pi),
                 torch.stack((b*p0,z),-1)),-1)
    return (q,p),b**(-5),torch.zeros((n,3))


def trial(n,r,steps,active):
    f=Adaptive(n,r,active)
    y,lapse,shift=reference(n,0)
    init=largest(f.fields(*y))
    res=dict(n=n,r=r,steps=steps,active=active,initial=init)
    for j in range(steps):
        try:
            y=rk4(f,y,lapse,shift,.10/steps,1)
        except torch.linalg.LinAlgError:
            return dict(**res,status='lost_frame',step=j+1)
        if not all(torch.isfinite(x).all() for x in y) or max(largest(x) for x in y)>100.:
            return dict(**res,status="amplitude_or_finiteness",step=j+1)
        if float(torch.linalg.eigvalsh(metric(y[0][:,:6])).min())<=0:
            return dict(**res,status="indefinite",step=j+1)
    target=reference(n,.10)[0]
    u=f.fields(*y)
    return dict(**res,status='finished',g_error=largest(y[0][:,:6]-target[0][:,:6]),
                pi_error=largest(y[1][:,:6]-target[1][:,:6]),C=largest(u[:,0]),D=largest(u[:,1:]))


def corner(n,r,shear):
    f=Adaptive(n,r)
    l=torch.tensor([[1.,shear,shear],[0.,1.,shear],[0.,0.,1.]])
    g=l.T @ l
    q=torch.zeros(n,8)
    q[:,:6]=torch.einsum('aij,ij->a',f.dual,g)
    p=torch.zeros_like(q)
    co=(1-2*(torch.arange(n)%2)).double()
    def action(a,b):
        return f.fields(a,b)[:,0].sum()
    def v(a,b):
        return torch.autograd.functional.hvp(action,(q,p),(a,b))[1]
    k,w=[],[]
    for j in range(6):
        x=p.clone()
        x[:,j]=co
        k.append((co[:,None]*v(x,p)[0][:,:6]).mean(0).numpy())
        w.append((co[:,None]*v(p,x)[1][:,:6]).mean(0).numpy())
    acc=-np.array(w).T @ np.array(k).T/f.delta[n//2]**2
    eig=np.linalg.eigvals(acc)
    target=np.array([-5.,-5.,-1.,-1.,0.,0.])
    err=float(np.max(abs(np.sort_complex(eig)-target)))
    return dict(shear=shear,n=n,r=r,scaled_trace=float(np.trace(acc)),
                roots=[[float(z.real),float(z.imag)] for z in eig],root_error=err)


def run():
    samples=[corner(8,2,t) for t in (0.,1.)]
    out=[]
    for n,r,steps in [(9,1,16),(13,3,16),(17,5,16),(17,7,16),(21,9,16),(21,9,32)]:
        for active in (False,True):
            rec=trial(n,r,steps,active)
            out.append(rec)
            print('adaptive',rec,flush=True)
    return dict(corners=samples,homogeneous_yz=out)


if __name__ == '__main__':
    record('adaptive_line',run,('staggered.py',))
