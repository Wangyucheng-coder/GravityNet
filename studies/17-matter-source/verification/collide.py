"""Resonant pairs. Recompute the finite-spacing defect with Decimal arithmetic."""
from fd import *
from decimal import Decimal as D,getcontext
from itertools import product
getcontext().prec=68
pi=D("3.1415926535897932384626433832795028841971693993751058209749445923078164")
def dsin(x):
    v=x;y=x
    for i in range(1,40):
        v*=-x*x/((2*i)*(2*i+1));y+=v
    return y
def dc(r):return D(math.comb(2*r,r))/(4**r*(2*r+1))
def pcharge(k,a,m):
    y=dsin(k*a/2)
    z=(1-y*y).sqrt()  # within the first Brillouin zone
    p=2*sum(dc(j)*y**(2*j+1) for j in range(m+1))/a
    v=z*sum(dc(j)*(2*j+1)*y**(2*j) for j in range(m+1))
    return p,p*v
K=np.array([[0,1,0],[2,1,0],[1,0,0],[1,2,0]],int)
def exact(n,m):
    a=2*pi/n
    d1,p1=pcharge(1,a,m);d2,p2=pcharge(2,a,m)
    defect=p2-2*p1
    lead=-(2*m+4)*dc(m+1)*D(2**(2*m+3)-2)*(a/2)**(2*m+2)
    V=(2*pi)**3
    mass=D("0.7")
    w1=(mass**2+d1**2).sqrt()
    w2=(mass**2+d1**2+d2**2).sqrt()
    amp=1/(4*V*w1*w2)
    assert defect<0
    return [n,float(defect),float(defect/lead),float(amp),float(abs(amp*defect))]
def matrix(n):
    # In this matrix element all four distinct modes must flip exactly once.
    # Vacuum contractions and higher oscillator levels therefore cannot contribute.
    a=2*math.pi/n
    w=np.sqrt(.7**2+((2*np.sin(K*a/2)/a)**2).sum(-1))
    V=(n*a)**3
    annih=np.zeros((4,16,16),complex)
    for j in range(4):
        for z in range(16):
            if z&(1<<j):annih[j,z-(1<<j),z]=1.
    value=np.zeros((16,16),complex)
    for x in product(range(n),repeat=3):
        X=np.tensordot(np.exp(1j*a*(K@x))/np.sqrt(2*V*w),annih,1)
        phi=X+X.conj().T
        square=phi@phi
        value+=a**3/24*(square@square)
    f,i=12,3
    occ=np.array([[(z>>j)&1 for j in range(4)] for z in range(16)])
    H=np.diag(occ@w)
    P=np.diag(occ@(np.sin(a*K[:,0])/a))
    rng=np.random.default_rng(8133)
    X=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16));X=X+X.conj().T
    comm=(H@X-X@H+value@P-P@value)[f,i]
    target=exact(n,0)
    assert abs(H[f,f]-H[i,i])<1.e-14
    assert abs(value[f,i]-target[3])<1.e-14 and abs(comm+target[4])<1.e-14
    return [n,float(H[f,f]-H[i,i]),float(value[f,i].real),float(comm.real),float(abs(comm+target[4]))]
def enumerate_pairs():
    # Each incoming pair is compared with the x-y permuted outgoing pair.
    # Keep four different legs, no reciprocal-vector folding, and all integer modes nonnegative.
    r=[]
    for n in (16,32,64):
        total=bad=0
        for i,j,p,q in product(range(5),repeat=4):
            if i+p!=j+q:continue
            src=((i,j),(p,q))
            dst=((j,i),(q,p))
            if len(set(src+dst))!=4 or src[0]>=src[1]:continue
            total+=1
            x=np.array(src)
            diff=np.sin(2*math.pi*x/n).sum(0)
            bad+=int(abs(diff[0]-diff[1])>1e-12)
        r.append([n,total,bad])
    return r
if __name__=='__main__':
    if Path('collide.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('COLLIDE',os.getpid(),flush=True)
    assert np.array_equal(K[:2].sum(0),K[2:].sum(0))
    assert np.array_equal(np.sort(K[:2],axis=1),np.sort(K[2:],axis=1))
    rows=[[exact(n,m) for n in (8,16,32,64,128,256,512,1024)] for m in range(3)]
    mat=[matrix(n) for n in (8,12)]
    for i,x in enumerate(rows):print('M',i,x[-1],flush=True)
    save('collide',dict(momenta=K.tolist(),degree=[0,1,2],digits=68,rows=rows,
         columns=['n','charge_mismatch','ratio_to_leading','interaction','commutator_modulus'],
         finite=mat,finite_columns=['n','free_gap','interaction','commutator','identity_error'],
         enumeration=enumerate_pairs(),enum_columns=['n','exchange_tests','nonzero_charge_defect']))
