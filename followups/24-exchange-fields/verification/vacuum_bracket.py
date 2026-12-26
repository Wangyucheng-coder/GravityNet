"""Fixed-hbar displacement anomaly. Compare a real-space matrix check with the
mode sum, then evaluate the shrinking-time-window law in three dimensions."""
from triple_cell import record, norm, math, np


def symbols(n,r):
    # Odd periodic box of length 2 pi; only nonnegative frequencies.
    a=2*np.pi/n
    m=np.arange(n//2+1,dtype=float)
    x=np.sin(a*m/2)**2
    u,v=np.polynomial.legendre.leggauss(84)
    u,v=(1+u)/2,v/2
    def newton(nodes,y,weights):
        lead=weights.copy()
        out=np.zeros_like(m)
        prod=np.ones_like(m)
        for j in nodes:
            lead=lead/(1-y*j)
            out+=lead.sum()*prod
            prod*=x-j
            lead*=y
        return out
    y=1-u*u
    poly=newton(x[1:r+1],y,v)
    d=np.sin(a*m)*poly/a
    err=m-d
    # Evaluate m-d directly from the divided-difference remainder in the
    # infrared, to avoid subtracting two nearly equal floating-point numbers.
    den=np.prod(1-y[:,None]*x[None,1:r+1],axis=1)
    for j in np.flatnonzero(x<.72):
        err[j]=(np.sin(a*m[j])/a*np.prod(x[j]-x[1:r+1])*
                np.sum(v*y**r/den/(1-y*x[j])))
    d[:r+1]=m[:r+1]
    t=np.sin(np.pi*u/2)**2
    u0=newton(x[:r+1],t[:,None]*u[None,:]**2,v[:,None]*v[None,:])
    staggered=2*np.sin(a*m/2)*u0/a
    assert max(abs(staggered[:r+1]-m[:r+1]))<1e-10
    staggered[:r+1]=m[:r+1]
    return m,d,err,staggered


def coefficient(r):
    c=math.factorial(r)**2/math.factorial(2*r+1)
    angular=4*np.pi*(1/(4*r+1)-2/(4*r+3)+1/(4*r+5))
    radial=.5*4**(-(4*r+3)/2)*math.gamma((4*r+3)/2)
    return ((2*r+1)*c/4)**2*angular*radial


def mode_sum(n,r,windows):
    assert n%2==1
    m,d,err,delta=symbols(n,r)
    multiplicity=np.where(m==0,1.,2.)
    perp=(1+delta[:,None]**2+delta[None,:]**2).ravel()
    wt=(multiplicity[:,None]*multiplicity[None,:]).ravel()
    total=np.zeros(len(windows))
    for i in range(r,len(m)):
        boundary=i==len(m)-1
        j=i if boundary else i+1
        diff=-2*d[i] if boundary else d[j]-d[i]
        one_minus=1+2*d[i] if boundary else err[j]-err[i]
        x,y=np.sqrt(perp+delta[i]**2),np.sqrt(perp+delta[j]**2)
        omega=x+y
        ratio=(d[i]*(delta[j]**2-delta[i]**2)/omega-x*diff)/np.sqrt(x*y)
        weight=wt*(one_minus*ratio/4)**2*(1 if boundary else 2)
        for h,w in enumerate(windows):
            total[h]+=weight.sum() if w==0. else weight @ np.exp(-(w*omega)**2)
    edge=float(n*d[-1]*(1+2*d[-1])/2)
    assert np.sqrt(total[0]) >= edge-1e-9
    return np.sqrt(total),edge


def real_check(n,r,width):
    s=n**3
    axis=np.arange(n)
    m,positive,_,half=symbols(n,r)
    k=np.rint(np.fft.fftfreq(n)*n).astype(int)
    d=np.sign(k)*positive[abs(k)]
    d1=np.fft.ifft(1j*d[:,None]*np.fft.fft(np.eye(n),axis=0),axis=0).real
    dx=np.kron(d1,np.eye(n*n))
    shift=np.repeat(np.cos(2*np.pi*axis/n),n*n)
    A=shift[:,None]*dx
    R=dx @ A-A @ dx-(dx @ shift)[:,None]*dx
    freq=half[abs(k)]
    w=np.sqrt(1+freq[:,None,None]**2+freq[None,:,None]**2+freq[None,None,:]**2)
    eye=np.eye(s).reshape(n,n,n,s)
    def apply(values):
        return np.fft.ifftn(values[...,None]*np.fft.fftn(eye,axes=(0,1,2)),axes=(0,1,2)).real.reshape(s,s)
    root=apply(np.sqrt(w))
    inv=apply(1/np.sqrt(w))
    rw=root @ R @ inv
    pair=(rw+rw.T)/2
    val=np.linalg.norm(pair,'fro')/np.sqrt(2.)
    e,u=np.linalg.eigh(apply(w))
    squeezed=u.T @ pair @ u
    filtered=np.exp(-.5*width**2*(e[:,None]+e[None,:])**2)*squeezed
    fv=np.linalg.norm(filtered,'fro')/np.sqrt(2.)
    expected,_=mode_sum(n,r,[0.,width])
    mismatch=max(abs(val-expected[0]),abs(fv-expected[1]))
    assert mismatch<1e-9
    return dict(n=n,r=r,tau=width,real_raw=float(val),real_filtered=float(fv),
                direct_mode_error=float(mismatch))


def run():
    real=[real_check(n,r,.35) for n,r in [(5,1),(7,2)]]
    families=[]
    for r in (1,2):
        constant=coefficient(r)
        critical=4*r/(4*r+3)
        samples=[]
        for n in (15,31,63,127,255,511,1023):
            a=2*np.pi/n
            widths=[0.,.35,a**.4,a**critical,a**.85]
            vals,edge=mode_sum(n,r,widths)
            sample=dict(S=n,raw=float(vals[0]),raw_edge_floor=edge,
                        fixed_tau_035=float(vals[1]),slow=float(vals[2]),critical=float(vals[3]),
                        fast=float(vals[4]),critical_ratio=float(vals[3]/np.sqrt(constant)))
            samples.append(sample)
            print("grid",r,n,sample["critical_ratio"],flush=True)
        assert samples[-1]['fixed_tau_035'] < samples[-2]['fixed_tau_035']
        assert samples[-1]['fast'] > samples[-2]['fast']
        assert samples[-1]['slow'] < samples[-2]['slow']
        families.append(dict(r=r,critical_exponent=critical,
                             asymptotic_critical_norm=math.sqrt(constant),values=samples))
    return dict(real_space_cross_checks=real,dimension=3,hbar=1,reference_mass=1,
                slow_exponent=.4,fast_exponent=.85,families=families)


if __name__=='__main__':
    record(run)
