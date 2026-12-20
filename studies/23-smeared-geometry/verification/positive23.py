"""Ordinary operator exponential of a finite-resolution quadratic form.
Cutoff estimates use the infinite tail, not a fit. All modes |k|<=M are included.
"""
from fd import *
from scipy.linalg import expm,eigvalsh
from scipy.integrate import solve_ivp
def make(m,t,width):
    x=np.arange(-m,m+1)
    w=np.maximum(1,np.abs(x));F=np.sinc(x*width/(2*math.pi))**2
    a,b=x[:,None],x[None,:]
    c,d=w[:,None],w[None,:]
    n=a+b; mask=n!=0;den=np.where(mask,n,1)
    h=mask*np.outer(F,F)/(4*math.pi*np.sqrt(c*d))
    K=h*(1j*(b*c+a*d)/den-.5/t)
    D=2*h*(1j*(b*c-a*d)/den-.5/t)
    K=K[::-1,::-1];D=D[::-1,:]
    assert peak(D-D.conj().T)<1e-12 and peak(K-K.T)<1e-12
    B=2*np.linalg.norm(K)+peak(eigvalsh(D))
    E=16/(width**4*m*m)
    tail=4*(2+.5/t)/(4*math.pi)*math.sqrt(2*((w*F**2).sum()+E)*E)
    return K,D,float(B),float(tail)
def gaussian(K,D,s):
    J=np.block([[-D.T,-2*K.conj()],[2*K,D]])
    d=len(K);A=expm(s*J)
    u=A[:d,:d];v=A[d:,:d]
    Z=np.linalg.solve(u.T,v.T).T
    sign,log=np.linalg.slogdet(u)
    assert abs(sign-1)<1.e-8 and peak(Z-Z.T)<1.e-8
    return float(np.exp(-.5*(log+s*np.trace(D).real))),Z
def ode(K,D,s):
    m=len(K)
    def rhs(t,a):
        Z=a[1:].reshape((m,m))
        return np.r_[np.trace(K.conj()@Z),(2*K+D@Z+Z@D.T+2*Z@K.conj()@Z).ravel()]
    z=solve_ivp(rhs,[0.,s],np.zeros(m*m+1,complex),method="DOP853",rtol=1e-11,atol=1e-13)
    assert z.success
    a=z.y[:,-1]
    val,Z=gaussian(K,D,s)
    err=max(abs(np.exp(a[0])-val),peak(Z-a[1:].reshape(m,m)))
    assert err<1.e-8
    return float(err)
def run(m,width,t=1.11,s=.25):
    K,D,B,E=make(m,t,width)
    radius=2*s*(B+E)
    var=float(2*np.linalg.norm(K)**2)
    mean=est=other=weak=None
    if radius<1.:
        mean,Z=gaussian(K,D,s)
        est=2*s*E/(1-radius)**2
        if m<=16:
            other=ode(K,D,s)
            eps=.002
            delta=(gaussian(K,D,eps)[0]+gaussian(K,D,-eps)[0]-2)/eps**2
            weak=abs(delta-var)
            assert weak<1.e-4
    return [m,width,B,E,radius,var,mean,est,other,weak]
if __name__=='__main__':
    if Path('positive23.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('POSITIVE23',os.getpid(),flush=True)
    rows=[]
    for w in (math.pi,math.pi/2,.8,.35):
        for m in (8,16,32,64,128,256):
            if time.perf_counter()-t0>205:raise TimeoutError()
            v=run(m,w);rows.append(v)
        print('P',w,*v[4:8],flush=True)
    save('positive23',dict(time=1.11,s=.25,rows=rows,columns=['M','width','B','tail_bound',
         'sufficiency','variance','finite_mean','cutoff_bound','ode_error','second_derivative_error']))
