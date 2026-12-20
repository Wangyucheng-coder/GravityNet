"""A proper-width readout after reconstructing the geometry. No primitive in the correction."""
from fd import *
from scipy.special import j0,j1
from scipy.integrate import quad
def reference(t,z):
    U=.68*j0(2*t);V=.68*2*j1(2*t)
    q=U*np.cos(2*z)
    lam=.5*t*t*(4*U**2+V**2)-t*U*V*np.cos(2*z)**2
    return q,lam
def density(t,lam):
    return np.exp(.25*lam)*t**(-.25)
def lengths(t,lam,step):
    q=density(t,lam)
    d=.5*step*(q+np.roll(q,-1))
    return q,np.r_[0.,np.cumsum(d[:-1])],float(d.sum())
def kernel(t,lam,h,radius):
    q,z,total=lengths(t,lam,h)
    r=np.abs(z[:,None]-z)
    k=(np.maximum(0.,1-(np.minimum(r,total-r)/radius)**2)**8)*q[None,:]
    return k/k.sum(axis=1)[:,None]
def shift(f,i):
    return np.roll(f,-i,axis=0)
def correct(K,L,r,l,off):
    # Reconstruct only finite distances from the given edge differences.
    m=len(r)
    down=shift(r-l,-off)
    ids=np.arange(m)
    ans=[]
    for v in (off,off-1):
        start=ids+v
        B=shift(L,v)-np.roll(K,v,axis=1)
        assert peak(B.sum(-1))<1e-11
        term=np.zeros(m);left=term.copy();right=term.copy()
        for step in range(1,1+m//2):
            k=(start+step)%m
            right+=down[k]
            term+=B[ids,k]*right
            if 2*step<m:
                k=(start-step)%m
                left-=down[(k+1)%m]
                term+=B[ids,k]*left
        ans.append(term)
    return ans
def continuum(t,radius):
    def val(x):return float(density(t,reference(t,x)[1]))
    def op(x,w):
        dist=quad(val,0,x,epsabs=1.e-12)[0]
        return max(0,1-(dist/radius)**2)**8*val(x)*([1,reference(t,x)[1]][w])
    area=lambda j:quad(lambda x:op(x,j),0,1,epsabs=1e-12,epsrel=1.e-12)[0]
    return area(1)/area(0)
def test(N,live,t,radius):
    m=N//2;h=2*math.pi/N
    z=h*np.arange(0,N,2)
    A,la=reference(t,z);B,lb=reference(t+h,z+h)
    wm=t+.5*h;wp=t+1.5*h
    C=shift(B,-1)
    D=((t+h)*(B+C)-wm*A)/wp
    r=wm/h*(B-A)**2;l=wm/h*(C-A)**2
    u=wp/h*(shift(D,1)-B)**2;v=wp/h*(D-B)**2
    p=la[0]+np.r_[0.,np.cumsum(r[:-1]-l[1:])]
    q=p+r;s=q+v
    assert max(peak(shift(q,-1)-p-l),peak(shift(s,1)-q-u))<1.e-9
    inputs=(p,q,s) if live else (la,lb,reference(t+2*h,z)[1])
    H,J,K=[kernel(t+i*h,g,2*h,radius) for i,g in enumerate(inputs)]
    a,b=correct(H,J,r,l,0);c,d=correct(J,K,u,v,1)
    initial=[H@r,H@l,J@u,J@v]
    exact=[J@q-H@p,shift(J@q,-1)-H@p,shift(K@s,1)-J@q,K@s-J@q]
    change=[x+y for x,y in zip(initial,(a,b,c,d))]
    def curl(e):return peak(e[0]+e[3]-e[1]-shift(e[2],-1))/(2*h*h)
    err=max(peak(g-e) for g,e in zip(exact,change))
    assert err<1.e-9 and curl(change)<1.e-6
    return [N,live,curl(initial),curl(change),err,float(H[0]@p),
            min(float(x.min())/h for x in change)]
if __name__=='__main__':
    if Path('rodwindow.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('RODWINDOW',os.getpid(),flush=True)
    t=1.11;width=.47
    target=continuum(t,width)
    rows=[]
    for N in (64,128,256,512,1024):
        for live in (False,True):
            if time.perf_counter()-t0>205:raise TimeoutError()
            a=test(N,live,t,width);a.append(float(abs(a[5]-target)));rows.append(a)
            print(N,live,'%.5g %.5g %.5g'%(a[2],a[3],a[-1]),flush=True)
    save('rodwindow',dict(rows=rows,time=t,width=width,target=target,
       columns=['N','dynamical','naive_curl','corrected_curl','direct_error',
                'readout','min_slope','continuum_error']))
