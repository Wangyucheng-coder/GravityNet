"""Nonlinear variable-frame Hamiltonian on full 3D grids.
All modes of the grid enter. Momentum and configuration coefficients are varied.
"""
import itertools
from adm_flow import record, Flow, rk4, initial, largest, metric, torch, np
from adaptive_line import make_frames, mv, adj, tr, Adaptive, reference as line_reference
from triaxial import reference
from staggered import staggered_symbols, pack
from local_frames import construct, frame

dims = (0,1,2)


def fft(x):
    return torch.fft.fftn(x,dim=dims,norm="forward")


def ifft(x):
    return torch.fft.ifftn(x,dim=dims,norm="forward").real


def packet(theta,b):
    phase = np.exp(.5j*theta)
    tq = np.eye(6,dtype=complex)
    tp = tq.copy()
    for axis,(i,j) in enumerate(((3,4),(3,5),(4,5))):
        u=1-b[axis]**2
        y=b[axis]/phase[axis]
        z=-u/phase[axis]**2
        tq[[i,j]]=np.array([[y,z],[u,y*(1+u)]]) @ tq[[i,j]]
        tp[[i,j]]=np.array([[y*(1+u),z],[u,y]]) @ tp[[i,j]]
    sh=np.r_[np.ones(3),phase[0]*phase[1],phase[0]*phase[2],phase[1]*phase[2]]
    return tp.T.conj()/sh[:,None],tq.T.conj()/sh[:,None]


class Full(Flow):
    def __init__(self,n,r):
        super().__init__(n,r,False)
        theta,d,b0=staggered_symbols(n,r)
        low=np.abs(np.rint(np.fft.fftfreq(n)*n)) <= r
        b=b0*(3-b0**2)/2
        b[low]=1.
        h=1-b0*b0
        h[low]=0.
        self.r=r
        self.one_axis=(theta,d,b)
        self.mat=torch.tensor(np.fft.ifft(1j*(d*b)[:,None]*np.fft.fft(np.eye(n),axis=0),axis=0).real)
        cube=lambda s: np.stack(np.meshgrid(s,s,s,indexing="ij"),-1)
        self.shift=torch.tensor(cube(np.exp(.5j*theta)*b))
        self.f=torch.tensor(cube(h))
        site=cube(np.arange(n)).reshape(-1,3)
        self.kernels=[]
        for axis in range(3):
            rows=[]
            for j,ix in enumerate(site):
                high=[i for i in range(3) if not low[ix[i]]]
                if axis not in high:
                    continue
                idx=high.index(axis)
                for signs in itertools.product((-1.,1.),repeat=idx):
                    c=b[ix].copy()
                    wt=1/h[ix[axis]]
                    for iv,u in zip(high[:idx],signs):
                        wt *= (1+u*c[iv])/2
                        c[iv]=u
                    rows.append((j,wt,c.copy()))
                    if idx+1<len(high):
                        for s in (-1.,1.):
                            l=c.copy()
                            l[axis]=s
                            rows.append((j,-wt*(1+s*c[axis])/2,l))
                    # If this was the last high axis the interpolated
                    # endpoint values of the symbol difference are zero.
            j=np.array([z[0] for z in rows])
            y=np.array([z[2] for z in rows])
            t=theta[site[j]]
            di=d[site[j]]
            maps=np.array([packet(a,u) for a,u in zip(t,y)])
            factors=np.exp(1j*(site @ t.T))*np.array([z[1] for z in rows])[None,:]
            mult=y[:,:,None]*y[:,None,:]
            for u in range(3):
                mult[:,u,u]=1
            self.kernels.append((torch.tensor(j),torch.tensor(y),torch.tensor(di),
                    torch.tensor(maps[:,0]),torch.tensor(maps[:,1]),torch.tensor(mult),
                    torch.tensor(np.exp(.5j*t)),torch.tensor(factors)))
        self.dual=metric(torch.eye(6),momentum=True).to(torch.complex128)
        self.lift=metric(torch.eye(6)).to(torch.complex128)

    def local(self,fr,mode,qk,pk):
        e,mu,co,uq,up=fr
        ix,b,delta,tq,tp,factors,phase=mode
        x=qk[ix]
        y=pk[ix]
        u,v=uq.to(x.dtype),up.to(x.dtype)
        h0=torch.einsum('nab,mb->nma',u,x[:,:6])
        p0=torch.einsum('nab,mb->nma',v,y[:,:6])
        def one(star):
            if star:
                k=torch.einsum('nij,mij,mj->nmi',co,factors,delta)
                h=metric(mv(tq,h0))
                pi=metric(mv(tp,p0),momentum=True)
            else:
                k=torch.einsum('nij,mj->nmi',co,b*delta)
                h=metric(h0)
                pi=metric(p0,momentum=True)
            d2=(k*k).sum(-1)
            kk=k[...,None,:]*k[..., :,None]
            hd=(h*k[...,None,:]).sum(-1)
            r=d2*tr(h)-(hd*k).sum(-1)
            cross=hd[..., :,None]*k[...,None,:]
            ric=.5*(d2[...,None,None]*h+tr(h)[...,None,None]*kk-cross-cross.transpose(-1,-2))
            grad=ric-3*r[...,None,None]*torch.eye(3)-2.5*tr(h)[...,None,None]*(
                     d2[...,None,None]*torch.eye(3)-kk)
            gp=2*pi-tr(pi)[...,None,None]*torch.eye(3)
            hg=torch.einsum('aij,nkij->nka',self.lift,grad)
            hp=torch.einsum('aij,nkij->nka',self.dual,gp)
            div=-2j*(pi*k[...,None,:]).sum(-1)
            if star:
                hg=mv(adj(tq),hg)
                hp=mv(adj(tp),hp)
                d=torch.einsum('nai,mai,nma->nmi',e.to(x.dtype),factors.to(x.dtype),div)
            else:
                d=torch.einsum('nai,nma->nmi',e.to(x.dtype),div)*b
            return r,d,hg,hp,d2
        a=one(True)
        b0=one(False)
        curv,direction,hg,hp,d2=[zz-yy for zz,yy in zip(a,b0)]
        highq=torch.cat((mv(adj(u)[:,None],hg),d2[...,None]*x[:,6:]),-1)
        highp=mv(adj(v)[:,None],hp)
        m6=mu[:,None,None]**6
        return torch.cat((-m6*curv[...,None],mu[:,None,None]*direction*phase,
                          m6*highq,m6*highp), -1)

    def high_part(self,axis,q,p,lapse=None,shift=None,slice0=slice(None)):
        kernel=self.kernels[axis]
        symb=kernel[:-1]
        coeff=kernel[-1][slice0]
        x=q.reshape(-1,8)[slice0]
        fr=make_frames(metric(x[:,:6]))
        v,w=fft(q),fft(p)
        out=self.local(fr,symb,v.reshape(-1,8),w.reshape(-1,8))
        result=(out*coeff[...,None]).sum(1).real
        def filt(a):
            return ifft(self.f[...,axis,None]*a).reshape(-1,a.shape[-1])
        hiq=filt(v)[slice0]
        hip=filt(w)[slice0]
        mass=.5*((hiq*result[:,4:12]).sum(-1)+(hip[:,:6]*result[:,12:]).sum(-1))
        if lapse is not None:
            test=torch.cat((lapse[...,None],shift),-1)
            return ((filt(fft(test))[slice0]*result[:,:4]).sum()+
                     (lapse.flatten()[slice0]*mass).sum())
        return result[:,:4],mass

    def chunks(self,axis):
        n=self.n**3
        size=max(1,12500//self.kernels[axis][0].numel())
        return [slice(i,min(i+size,n)) for i in range(0,n,size)]

    def base(self,q,p):
        dc=ifft(self.shift*fft(self.densities(q,p)))
        return torch.cat((self.c(q,p)[...,None],dc),-1)

    def fields(self,q,p):
        values=self.base(q,p)
        for axis in range(3):
            parts=[self.high_part(axis,q,p,slice0=sl) for sl in self.chunks(axis)]
            row=torch.cat([x[0] for x in parts]).reshape(values.shape)
            values=values+ifft(self.f[...,axis,None]*fft(row))
            values[...,0]+=torch.cat([x[1] for x in parts]).reshape(values.shape[:-1])
        return values

    def rhs(self,q,p,lapse,shift):
        q,p=q.detach().requires_grad_(),p.detach().requires_grad_()
        h=(self.base(q,p)*torch.cat((lapse[...,None],shift),-1)).sum()
        dq,dp=torch.autograd.grad(h,(q,p))
        for axis in range(3):
            for sl in self.chunks(axis):
                f=self.high_part(axis,q,p,lapse,shift,sl)
                a,b=torch.autograd.grad(f,(q,p))
                dq+=a
                dp+=b
        return dp,-dq


def collapse_test(f):
    n=f.n
    u,l,s=line_reference(n,0.)
    q,p=(x[:,None,None,:].expand(n,n,n,8) for x in u)
    lapse=l[:,None,None].expand(n,n,n)
    shift=s[:,None,None,:].expand(n,n,n,3)
    one=Adaptive(n,n//2-1)
    v=one.rhs(*u,l,s)
    w=f.rhs(q,p,lapse,shift)
    err1=max(largest(a[:,None,None,:]-b) for a,b in zip(v,w))
    err2=largest(one.fields(*u)[:,None,None,:]-f.fields(q,p))
    return dict(n=n,vector_field_difference=err1,density_difference=err2)


def hessian_test(f):
    n=f.n
    e=np.array([[1.,1.,1.],[0.,1.,1.],[0.,0.,1.]])
    info=frame(e)
    g=torch.tensor(e.T @ e)
    q=torch.zeros(n,n,n,8)
    q[...,:6]=pack(g)
    p=torch.zeros_like(q)
    l=torch.ones((n,n,n))
    s=torch.zeros(n,n,n,3)
    rng=np.random.default_rng(1243)
    a,b=(torch.tensor(rng.normal(size=q.shape)) for _ in range(2))
    a[...,6:]=b[...,6:]=0.
    fq,fp=fft(a).numpy(),fft(b).numpy()
    dh,dp=np.zeros_like(fq),np.zeros_like(fp)
    c=np.zeros((n,n,n,4),complex)
    for ix in itertools.product(range(n),repeat=3):
        th,d,v=(x[list(ix)] for x in f.one_axis)
        kv,km,rows,*_=construct(e,info,th,d,v)
        h,j=fq[ix][:6],fp[ix][:6]
        dh[ix][:6]=km @ j
        dp[ix][:6]=-kv @ h
        c[ix]=rows @ np.r_[h,j]
    target=[ifft(torch.tensor(z)) for z in (dh,dp,c)]
    def compare(h):
        def values(y):
            h1,p1=q+y*a,p+y*b
            return (*f.rhs(h1,p1,l,s), f.fields(h1,p1))
        return [(r-t)/(2*h) for r,t in zip(values(h),values(-h))]
    coarse=compare(1.e-4)
    fine=compare(5.e-5)
    errs=[largest((4*u-v)/3-w)/max(1.,largest(w)) for u,v,w in zip(fine,coarse,target)]
    return dict(n=n,r=f.r,relative_errors=errs,largest=max(errs))


def nonlinear(f,source,steps,stop):
    n=f.n
    if source=="shear":
        y,l,s=reference(n,0.)
    else:
        y,l,s=initial(n)
        phase=torch.tensor(np.stack(np.meshgrid(*[np.exp(.5j*f.one_axis[0])]*3,indexing="ij"),-1))
        s=ifft(phase*fft(s))
    out=dict(n=n,r=f.r,steps=steps,t=stop,source=source,initial=largest(f.fields(*y)))
    for i in range(steps):
        try:
            y=rk4(f,y,l,s,stop/steps,1)
        except torch.linalg.LinAlgError:
            return dict(**out,status='lost_frame',step=i+1)
        if not all(torch.isfinite(x).all() for x in y) or max(largest(x) for x in y)>100.:
            return dict(**out,status='amplitude_or_finiteness',step=i+1)
        if float(torch.linalg.eigvalsh(metric(y[0][...,:6])).min())<=0:
            return dict(**out,status='indefinite',step=i+1)
    c=f.fields(*y)
    if source=="shear":
        ref=reference(n,stop)[0]
        out.update(g_error=largest(y[0][...,:6]-ref[0][...,:6]),pi_error=largest(y[1][...,:6]-ref[1][...,:6]))
    return dict(**out,status="finished",C=largest(c[...,0]),D=largest(c[...,1:]))


def run():
    out=[]
    for n in [4,6]:
        f=Full(n,n//2-1)
        a=collapse_test(f)
        b=hessian_test(f)
        print("independent_checks",a,b,flush=True)
        assert a["vector_field_difference"] < 1e-7 and a["density_difference"] < 1e-7
        assert b["largest"]<2e-6
        trials=[nonlinear(f,"shear",8,.1),nonlinear(f,"tensor",8,.16)]
        if n==6:
            trials.append(nonlinear(f,"shear",16,.1))
        out.append(dict(line=a,flat=b,trajectories=trials))
        print("done grid",n,flush=True)
    return dict(samples=out)


if __name__=='__main__':
    record('adaptive_box',run,('staggered.py','triaxial.py','local_frames.py','adaptive_line.py'))
