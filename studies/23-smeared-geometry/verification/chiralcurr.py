"""Test directional stress modes of one null edge algebra.
The commuting zero and zone-edge coordinates are fixed to zero in this test.
"""
from fd import *
def direct(n,indices):
    i=np.eye(n)
    K=np.roll(i,1,axis=1)-np.roll(i,-1,axis=1)
    lam,U=np.linalg.eigh(1j*K)
    W=((U*abs(lam))@U.conj().T+1j*K)*.5
    F=(2*i+np.roll(i,1,axis=1)+np.roll(i,-1,axis=1))*.25
    out=[]
    for A in (W,F@W@F.T):
        C=2*A*A/(4*(2*math.pi/n))**2
        data=[]
        for m in indices:
            z=np.exp(2j*math.pi*np.arange(n)*m/n)
            data.append([float(np.real(v@C@v.conj())) for v in (z,z.conj())])
        out.append(data)
    return np.array(out)
def convolution(n,indices,apply_filter):
    h=2*math.pi/n
    k=np.arange(n)
    D=np.where((k>0)&(k<n//2),np.sin(h*k)/h,0.)
    if apply_filter:D*=np.cos(.5*h*k)**4
    return np.array([[.5*D@D[(r-k)%n] for r in (m,-m)] for m in indices])
def test(n):
    indices=(2,3,4,7)
    data=np.stack([convolution(n,indices,v) for v in (False,True)])
    check=None
    if n<=256:
        check=peak(direct(n,indices)-data)
        assert check<1e-8
    assert peak(data[0,:,0]-data[0,:,1])<1e-8
    # Independent smooth smear with exponentially decaying Fourier coefficients.
    k=np.arange(1,min(50,n//2-1))
    a=convolution(n,k,True)
    smooth=float(np.sum(np.exp(-.6*k)*a.sum(1)))
    return [n,check,*data[0,1].tolist(),*data[1,1].tolist(),float(data[1,1,0]-data[1,1,1]),smooth]
if __name__=='__main__':
    if Path('chiralcurr.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('CHIRALCURR',os.getpid(),flush=True)
    cases=[test(n) for n in (32,64,128,256,512,1024,2048,4096)]
    print('RESULTS',cases[-1],flush=True)
    full=convolution(512,range(2,9),True)
    k=np.arange(1,50)
    save('chiralcurr',dict(rows=cases,columns=['N','direct_error','raw_forward',
          'raw_reverse','filtered_forward','filtered_reverse','commutator_m3','smear'],
          samples_512=full.tolist(),m_values=list(range(2,9)),
          target_smooth=float(np.sum(np.exp(-.6*k)*(k**3-k)/12))))
