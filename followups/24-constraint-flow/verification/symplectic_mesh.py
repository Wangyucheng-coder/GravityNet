"""A local symplectic half-grid transport and the third-order Weyl test."""
from adm_flow import Flow, initial, rk4, record, largest, metric, torch, np
from staggered import Native, fourier, real_space
from polynomial_adm import data as make_data, adjdet


class Symplectic(Native):
    def __init__(self,n,r):
        super().__init__(n,r)
        # Each 3-D axis affects exactly two off-diagonal metric components.
        # Store 1-D blocks. The momentum factors are inverse adjoints.
        self.blocks=[]
        theta = torch.tensor(2*np.pi*np.fft.fftfreq(n))
        b = torch.tensor(self.b)
        u = 1-b*b
        y = b*torch.exp(-.5j*theta)
        for i,(a,c) in enumerate(((3,4),(3,5),(4,5))):
            shape=[1,1,1]
            shape[i]=n
            self.blocks.append((a,c,[x.reshape(shape) for x in (y,-torch.exp(-1j*theta)*u,u,y*(1+u))]))

    def transform(self,x,mom=False,adj=False):
        cols=list(x.unbind(-1))
        for a,c,block in (reversed(self.blocks) if adj else self.blocks):
            b,d,e,f=block
            if mom:
                b,f=f,b
            if adj:
                b,d,e,f=b.conj(),e.conj(),d.conj(),f.conj()
            xa,xc=cols[a],cols[c]
            cols[a],cols[c]=b*xa+d*xc,e*xa+f*xc
        return torch.stack(cols,-1)

    def at_vertex(self,q):
        return real_space(self.transform(fourier(q)))

    def fields(self,q,p):
        bg=torch.tensor([1.,1.,1.,0.,0.,0.,0.,0.])
        z=q-bg
        a,b=fourier(z),fourier(p)
        qn,pn=a*self.phase.conj(),b*self.phase.conj()
        qc,pc=self.transform(a),self.transform(b,mom=True)
        qv,pv=real_space(qc)+bg,real_space(pc)
        cn,dn,qn1,pn1=self.linear(qn,pn,"native")
        cc,dc,qc1,pc1=self.linear(qc,pc,"vertex")
        dq=real_space(qn1*self.phase-self.transform(qc1,adj=True))
        dp=real_space(pn1*self.phase-self.transform(pc1,mom=True,adj=True))
        pair=self.value(z*dq+p*dp).sum(-1)/2
        c=self.collocated.c(qv,pv)+real_space(cn-cc)+pair
        raw=self.collocated.densities(qv,pv)
        d=real_space(self.shift*(dn+self.av*(fourier(raw)-dc)))
        return torch.cat((c[...,None],d),-1)

    def clock(self,q,p):
        mask=torch.tensor([1.,1.,1.,1.,1.,1.,0.,1.])
        u=self.fields(q*mask,p*mask)
        d0=self.value(u[...,1:],True)
        g=metric(self.at_vertex(q)[...,:6])
        d=torch.linalg.det(g)
        t=(d0*torch.linalg.solve(g,d0[...,None]).squeeze(-1)).sum(-1)
        c0=u[...,0]/d**2.5
        return torch.sqrt(torch.sqrt(d)*(-c0+torch.sqrt(c0**2-t)))


def check_linear(n,r):
    f=Symplectic(n,r)
    rng=np.random.default_rng(187711)
    shape=(n,n,n,8)
    q=torch.zeros(shape)
    q[...,:3]=1.
    p=torch.zeros_like(q)
    z,m=(torch.tensor(rng.normal(size=shape)) for _ in range(2))
    target=(z*m).sum()
    tq,tp=f.transform(fourier(z)),f.transform(fourier(m),mom=True)
    inv_q=largest(real_space(f.transform(tq,mom=True,adj=True))-z)
    inv_p=largest(real_space(f.transform(tp,adj=True))-m)
    pairing=abs(float((real_space(tq)*real_space(tp)).sum()-target))/z.numel()
    def native(x):
        return fourier(x)*f.phase.conj()
    def energy(x,y):
        return f.fields(x,y)[...,0].sum()
    _, gradients=torch.autograd.functional.hvp(energy,(q,p),(z,m))
    c,d,dc,dp=f.linear(native(z),native(m),"native")
    lin=torch.autograd.functional.jvp(f.fields,(q,p),(z,m))[1]
    initial_res=max(largest(lin[...,0]-real_space(c)),largest(lin[...,1:]-real_space(d*f.shift)))
    err=max(largest(real_space(f.phase*dc)-gradients[0]),largest(real_space(f.phase*dp)-gradients[1]))
    actual=torch.autograd.functional.jvp(f.fields,(q,p),(gradients[1],-gradients[0]))[1]
    wave=f.modes['native'][0]
    rate=max(largest(actual[...,0]-real_space(1j*(wave*d).sum(-1))),
             largest(actual[...,1:]-real_space(f.shift*5j*c[...,None]*wave)))
    assert max(inv_q,inv_p,pairing)<1e-11 and max(initial_res,err,rate)<1e-8
    return dict(n=n,r=r,position_roundtrip=inv_q,momentum_roundtrip=inv_p,
                pairing=pairing,linear_constraints=initial_res,hessian=err,linear_propagation=rate)


def exact_band():
    n,r=23,10
    f=Symplectic(n,r)
    q,p,l,k,x,y=make_data(n,919117)
    q,p=q.detach(),p.detach()
    orig=f.collocated
    adj,d=adjdet(metric(q[...,:6]))
    dc=orig.densities(q,p)
    dx=orig.grad(x)
    w=d[...,None]**4*torch.einsum("...ij,...j->...i",adj,l[...,None]*orig.grad(k)-k[...,None]*orig.grad(l))
    drag=(x*orig.grad(l)).sum(-1)-5*l*torch.einsum("...ii->...",dx)
    rel=torch.einsum('...j,...ji->...i',x,orig.grad(y))-torch.einsum('...j,...ji->...i',y,dx)
    refs=torch.stack(((w*dc).sum(-1).mean(),(drag*orig.c(q,p)).mean(),(rel*dc).sum(-1).mean()))
    q,p=f.sample(q).requires_grad_(),f.sample(p).requires_grad_()
    def grad(z,idx):
        return torch.autograd.grad((z*f.fields(q,p)[...,idx]).sum()/n**3,(q,p))
    ca,cb=grad(l,0),grad(k,0)
    da,db=grad(f.sample(x,True),slice(1,None)),grad(f.sample(y,True),slice(1,None))
    def pb(a,b):
        return ((a[0]*b[1]-a[1]*b[0]).sum()*n**3)
    val=torch.stack((pb(ca,cb),pb(da,ca),pb(da,db)))
    assert largest(val-refs)<1e-10
    return dict(n=n,r=r,residual=(val-refs).tolist(),actual=val.tolist(),target=refs.tolist())


def ordering():
    # Site derivatives in all six independent metric components and momenta.
    # Only the two scalar species are set to zero, with zero cross-site overlap.
    def kinetic(z):
        g=metric(z[:6])
        pi=metric(z[6:],momentum=True)
        a,b,c,d,e,f=z[:6].unbind()
        det=a*b*c+2*d*e*f-a*f*f-b*e*e-c*d*d
        h=g @ pi
        return det**2*(torch.trace(h @ h)-torch.trace(h)**2/2)
    deriv=kinetic
    for _ in range(3):
        deriv=torch.func.jacrev(deriv)
    def jet(v):
        return deriv(torch.tensor([1.,1.,1.,.25,0.,0.,0.,0.,0.,v,0.,0.])).numpy()
    perm=np.r_[6:12,0:6]
    t=jet(1.)*jet(0.)[np.ix_(perm,perm,perm)]
    # Test coordinates x,y,z of a site displacement. For dx != 0, both
    # dy and dz nonzero imply that all intersite brackets vanish.
    out=[]
    for n,r in [(11,1),(23,10),(41,10),(65,10)]:
        from staggered import staggered_symbols
        _,_,b=staggered_symbols(n,r)
        s=np.fft.ifft(b**2).real
        locations=[(i,j,0) for i in range(1,n) for j in range(n)]
        locations += [(i,0,k) for i in range(1,n) for k in range(1,n)]
        factors=np.zeros((len(locations),12))
        for l,(i,j,k) in enumerate(locations):
            factors[l,3]=(k==0)*s[i]*s[j]
            factors[l,4]=(j==0)*s[i]*s[k]
        factors[:,6:]=-factors[:,:6]
        raw=np.einsum('abc,ia,ib,ic->i',t,factors,factors,factors,optimize=True)
        signal=float(raw @ (1-np.cos(2*np.pi*np.array(locations)[:,0]/n))/48)
        x=.25
        fa=-4*x*(1-x*x)
        faa=-4+12*x*x
        fbb=-4+4*x*x
        target=-fa*(faa*sum(s**3)+fbb*s[0]**3)*float(
            np.sum(s**3*(1-np.cos(2*np.pi*np.arange(n)/n))))/16
        assert abs(signal-target)<2e-13
        out.append(dict(n=n,r=r,raw_over_hbar2_n6=signal,
                        closed_value=target,difference=float(abs(signal-target))))
    assert abs(out[0]["raw_over_hbar2_n6"])>1e-7 and abs(out[-1]["raw_over_hbar2_n6"])>1e-10
    return out


def run():
    tests=[check_linear(n,r) for n,r in [(8,1),(12,2),(14,5)]]
    print("canonical linear complete",flush=True)
    band=exact_band()
    signal=ordering()
    print("ordering complete",signal,flush=True)
    rows=[]
    for n,r,steps in [(9,1,16),(13,3,16),(17,5,16),(17,7,16),(17,7,32)]:
        f=Symplectic(n,r)
        state, lapse, shift=initial(n)
        y=tuple(f.sample(z) for z in state)
        ini=largest(f.fields(*y))
        final=rk4(f,y,lapse,f.sample(shift,True),.16,steps)
        row=f.read(*final,lapse)
        rows.append(dict(n=n,r=r,steps=steps,initial=ini,**row))
        print("canonical",n,r,row['C'],row['D'],flush=True)
    return dict(transport=tests,band=band,naive_ordering=signal,trajectories=rows)


if __name__=='__main__':
    record('symplectic_mesh',run,('staggered.py',))
