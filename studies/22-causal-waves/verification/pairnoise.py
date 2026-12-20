"""Adjacent parallel null edges of the two parity classes; hbar=1."""
from fd import *
def test(n):
    h=math.pi/n;w=1+h/2;m=n+1
    mass=np.ones(m);mass[[0,-1]]=.5
    J=np.kron([[0.,1.],[-1.,0.]],np.eye(m))
    q,p=np.split(np.eye(2*m),2,axis=0)
    D=np.diff(np.eye(m),axis=0)
    pplus=p-D.T@D@q
    qnext=q+pplus/mass[:,None]/w
    L=math.sqrt(w)*(qnext[1:]-q[:-1])
    K=L@J@L.T
    ref=np.eye(n,k=1)-np.eye(n,k=-1)
    err=peak(K-ref)
    assert err<1.e-10
    v,U=np.linalg.eigh(1j*K)
    floor=np.sum(np.abs(v))*.5
    exact=float(abs(np.cos(math.pi*np.arange(1,n+1)/(n+1))).sum())
    assert abs(floor-exact)<1e-9
    # A physical (not necessarily pure) covariance attaining the simultaneous bound.
    A=J@L.T@np.linalg.inv(K);B=np.eye(2*m)-A@L
    Z=(U*abs(v))@U.conj().T
    V=.5*(A@Z.real@A.T+B@B.T)
    psd=float(np.linalg.eigvalsh(V+.5j*J)[0])
    measured=float(np.trace(L@V@L.T))
    assert psd>-1.e-7 and abs(measured-exact)<1.e-7
    # Reference with unit vacuum covariance in the (sqrt(w) q,pplus/sqrt(w)) variables.
    R=np.vstack([math.sqrt(w)*q,pplus/math.sqrt(w)])
    Lr=L@np.linalg.inv(R)
    noise=.5*np.sum(Lr*Lr,axis=1)
    neg=float((measured-np.sum(noise))/(n*h*h))
    assert neg<0.
    mean=math.sqrt(w)*(.23*np.cos(np.arange(n)*h)-.23*np.cos(np.arange(1,m)*h))
    obs=(noise+mean**2)/h**2
    delta=peak((obs-noise/h**2)-mean**2/h**2)
    assert delta<1e-8
    return [n,err,exact,measured,psd,measured/(n*h**2),float(noise.mean()/h**2),
            neg,float(2*noise[0]**2/h**4),delta]
if __name__=='__main__':
    if Path('pairnoise.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('PAIRNOISE',os.getpid(),flush=True)
    rows=[]
    for n in (4,8,16,32,64,128,256):
        if time.perf_counter()-t0>210:raise TimeoutError()
        v=test(n);rows.append(v)
        print(n,'%.8g %.8g %.8g'%(v[5],v[7],v[8]),flush=True)
    save('pairnoise',dict(rows=rows,columns=['N','skew_error','exact_bound','observed',
          'uncertainty_min','slope_min','reference_slope','shifted_negative_mean',
          'one_edge_variance','coherent_mean_error']))
