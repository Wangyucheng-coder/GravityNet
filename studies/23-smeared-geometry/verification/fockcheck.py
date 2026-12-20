"""Small independent Fock-space comparison at three real-field oscillator labels.
Construct the spatial primitive from the original product of momentum and gradient.
"""
from positive23 import *
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply
def direct(d,width,t=1.11):
    M=sp.diags(np.sqrt(np.arange(1,d)),1,shape=(d,d),format='csr')
    annih=[sp.kron(sp.kron(sp.eye(d**j),M,format='csr'),sp.eye(d**(2-j)),format='csr')
           for j in range(3)]
    Z=sp.csr_matrix((d**3,d**3),dtype=complex)
    Y={};P={}
    for r in (-1,0,1):
        f=np.sinc(r*width/(2*math.pi))**2
        Y[r]=f*(annih[1+r]+annih[1-r].T)/math.sqrt(2.)
        P[r]=-1j*f*(annih[1+r]-annih[1-r].T)/math.sqrt(2.)
    for r in Y:
        for s in Y:
            if r+s==0:continue
            # Fourier convention exp(-ikz); all three reference frequencies are 1.
            op=P[r]@(-1j*s*Y[s])+(-1j*r*Y[r])@P[s]
            Z=Z+(op/(-1j*(r+s))-(Y[r]@Y[s])/(2*t))/(2*math.pi)
    assert sp.linalg.norm(Z-Z.conj().T)<1e-9
    e=np.zeros(d**3);e[0]=1
    K,D,_,_=make(1,t,width)
    var=float(np.linalg.norm(Z@e)**2)
    # Two levels cannot represent two quanta in the same mode.
    omitted=float(2*np.linalg.norm(np.diag(K))**2) if d==2 else 0.
    assert abs(var+omitted-float(2*np.linalg.norm(K)**2))<1.e-12
    rows=[]
    for s in (.25,.5):
        test=expm_multiply(Z*s,e)[0]
        target=gaussian(K,D,s)[0]
        rows.append([float(test.real),target,float(abs(test-target))])
    return [d,width,var,omitted,rows]
if __name__=='__main__':
    if Path('fockcheck.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('FOCK23',os.getpid(),flush=True)
    rows=[direct(d,w) for w in (.35,1.57) for d in (2,3,4,6,8,12)]
    for v in rows:
        if v[0]==12:
            print(v,flush=True)
            assert max(y[-1] for y in v[-1])<1e-9
    save('fockcheck',dict(rows=rows,columns=['levels','sigma','variance','omitted_pair_variance','first_and_second_exponential'],
         records=['direct','gaussian','error']),('positive23.py',))
