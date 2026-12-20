"""Quantum homogeneous wave packets, plus a separate classical constrained patch.
The sign in the wave-packet Hamiltonian is checked against raw matrix loops.
"""
from link_core import *
from scipy.linalg import norm
from itertools import product
import gc

def chart(x,r):
    """Identity up to r, zero outside 2r. Smooth periodic chart for 2r < pi."""
    w=np.abs(x)/r-1.
    q=x.copy()
    k=(w>0)&(w<1)
    a=np.exp(-1./(1-w[k])); b=np.exp(-1./w[k])
    q[k]*=a/(a+b);q[w>=1]=0.
    return q
def ro(i,u,a):
    B=a*np.cross(np.eye(3)[i],np.eye(3)).T*u/4
    R=np.linalg.solve(np.eye(3)-B,np.eye(3)+B)
    return R@R
def check_angles():
    n=12;eta=2*np.pi/n;a=eta**.25
    K=-chart(2*np.pi*np.fft.fftfreq(n),1.35)
    alpha=4*np.arctan(a*K/4)
    err=0.
    for sector in (-1,1):
        for i in range(3):
            j=(i+1)%3
            for x,y in product(range(n),repeat=2):
                axial0=0.
                for d0,e0 in product((-1,1),repeat=2):
                    u=ro(i,d0*K[x],a);v=ro(j,e0*sector*K[y],a)
                    W=u@v@u.T@v.T
                    axial0+=d0*e0*(W[j,i]-W[i,j])/8
                ref=sector*np.sin(alpha[x])*np.sin(alpha[y])*(1-2*np.sin(alpha[x]/2)**2*np.sin(alpha[y]/2)**2)
                err=max(err,abs(ref-axial0))
    assert err<1.e-12
    return float(err)
def wave(n):
    eta=2*np.pi/n;a=eta**.25
    q=(np.arange(n)-n//2)*eta
    E=1+chart(q,.49)
    K=-chart(2*np.pi*np.fft.fftfreq(n),1.35)
    alpha=4*np.arctan(a*K/4)
    u=np.sin(alpha)/a
    v=u*np.sin(alpha/2)**2
    ones=np.ones(n)
    coeff=[];tags=[];ops=[]
    # Per axis operation is E**r times Fourier multiplier times E**l.
    def add(tag,b,mode=-1,bond=-1,order=0,obs=-1,first=True):
        row=[]
        for i in range(3):
            left=right=0.
            if bond>=0:
                power=-.5 if i==bond else .5
                if order==0:left=power
                else:right=power
            if mode==-2:left=-.5 # scalar p=1
            if obs>=0:
                val=1.5 if i==obs else -.5
                if first:right+=val
                else:left+=val
            row.append((left,right,mode if i!=bond and mode>=0 else -1))
        tags.append(tag);coeff.append(b);ops.append(row)
    add('psi',1.)
    for label,obs,first in [('h',-1,True),('hc',0,True),('hc',1,True),('ch',0,False),('ch',1,False)]:
        sg=-1 if obs==1 else 1
        if label=='hc':add('c',sg,obs=obs)
        add(label,sg*.5,-2,obs=obs,first=first)
        for j,mode,order in product(range(3),range(2),range(2)):
            add(label,sg*(-.5 if mode==0 else 1.),mode,j,order,obs,first)
    factors=[]
    for i,center in enumerate((.25,.5,.5)):
        w=np.exp((-q*q/2-1j*q*center)/eta)
        w/=norm(w)
        chars=list(dict.fromkeys(z[i] for z in ops))
        cols=[]
        for l,r,m in chars:
            z=E**r*w
            if m>=0:z=np.fft.ifft((u if m==0 else v)*np.fft.fft(z))
            cols.append(E**l*z)
        R=np.linalg.qr(np.column_stack(cols),mode='r')
        factors.append(R[:,[chars.index(z[i]) for z in ops]])
        del cols
    def state(label,equal=False):
        ids=[j for j,val in enumerate(tags) if val==label]
        weight=np.array([coeff[j]*(-1 if equal and j!=ids[0] else 1) for j in ids])
        return np.einsum('ir,jr,kr,r->ijk',*(f[:,ids] for f in factors),weight)
    psi,h,c,hc,ch=[state(tag) for tag in ('psi','h','c','hc','ch')]
    assert abs(norm(psi)-1)<1.e-11
    assert abs(np.vdot(c,h)-np.vdot(psi,ch))<1.e-11
    vel=2*np.vdot(c,h).imag/eta
    acc=2*np.vdot(h,ch-hc).real/eta**2
    return [n,float(a),float(norm(h)),float(norm(state('h',True))),float(vel),float(acc)]

def patch(a,r=6):
    u=(t.arange(2*r+1)-r)*a
    x,y,z=t.meshgrid(u,u,u,indexing='ij')
    psi=1+.05*(t.cos(x)+t.cos(y+z))
    R=.4*(t.cos(x)+2*t.cos(y+z))/psi**5
    rate=.8
    U=(R+6*rate**2).sqrt()
    N=.55+.06*t.cos(x+y)+.05*t.sin(z)
    p=psi**6*U
    E=(psi[...,None,None]**4*I).requires_grad_()
    K=(rate*psi[...,None,None]**2*I).requires_grad_()
    phi=t.zeros_like(p)
    def point(z):return z[r,r,r].detach()
    density0=loop(geom(E,a),K,a)+scalar(E,phi,p,a)
    gE,gK=t.autograd.grad((density0*N).sum(),(E,K),create_graph=True)
    # Freeze the variation vector before taking the second derivative.
    de=-gK.detach();dk=gE.detach()
    z1=((gE*de)+(gK*dk)).sum()
    d2=-t.autograd.grad(z1,K)[0]
    q=point(E);b=point(de);c=point(d2)
    v=t.linalg.det(q).sqrt()
    w=t.linalg.solve(q,b)
    ell=.5*t.trace(w)
    dl=.5*t.trace(t.linalg.solve(q,c)-w@w)
    C=q@q.T/v
    dC=(b@q.T+q@b.T)/v-ell*C
    ddC=(c@q.T+q@c.T+2*b@b.T)/v-2*ell*dC-(ell**2+dl)*C
    # Independent continuum geometry at a point where grad psi = 0.
    f=1.1;n=.61
    Hpsi=-.05*t.tensor([[1.,0.,0.],[0.,1.,1.],[0.,1.,1.]])
    HN=-.06*t.tensor([[1.,1.,0.],[1.,1.,0.],[0.,0.,0.]])
    Ric=-2*(Hpsi+t.trace(Hpsi)*I)/f
    S=(HN-n*Ric)/f**4
    ref=(t.trace(S)*I-2*S-2*n*rate**2*I)*n*f**2
    err=float(abs(point(density0)))
    first=float(abs(dC-n*rate*f**2*I).max())
    second=float(abs(ddC-ref).max())
    scalarerr=float(abs((3*n*rate-ell)*n*point(U)))
    return [a,err,first,second,scalarerr],dict(Ctt=ddC.tolist(),ref=ref.tolist())

def main():
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    print('PACKETS',os.getpid(),flush=True)
    trig=check_angles()
    waves=[]
    for n in (256,1024,4096,16384,65536):
        row=wave(n)
        waves.append(row)
        print('W',n,*['%.6g'%u for u in row[1:]],flush=True)
        gc.collect()
    ts=[]
    for a in (.2,.1,.05,.025,.0125):
        w0,vals=patch(a)
        ts.append(w0)
        print('P',*['%.6g'%x for x in w0],flush=True)
        gc.collect()
    radius=max(abs(np.array(patch(.05,7)[0])-np.array(ts[2])))
    assert radius<1.e-9
    assert waves[-1][2]<waves[-2][2] and waves[-1][3]>.8
    assert abs(waves[-1][4]-.5)<.02 and abs(waves[-1][5]+.125)<.03
    assert all(a<b for a,b in zip(ts[-1][1:],ts[-2][1:]))
    assert max(ts[-1][1:])<.01
    save('packets',dict(torch=str(t.__version__),wave=waves,patch=ts,point=vals,
      angular_error=trig,radius_error=float(radius),
      qcolumns=['levels','a','opposite_residual','same_residual','shear_velocity','shear_acceleration'],
      pcolumns=['a','constraint','velocity','acceleration','scalar_acceleration']),
      ('link_core.py',))
if __name__=='__main__':
    if Path('packets.json').exists():raise FileExistsError('Use a fresh directory')
    main()
