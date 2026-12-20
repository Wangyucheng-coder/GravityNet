"""A dyadic enclosure for a specific three-cell truncation.
All array arithmetic in the proof is Python integer (NumPy object arrays).
Only candidate selection and the independent complex comparison use floats.
"""
from fd import *
from fractions import Fraction as F
from itertools import product,combinations
S=1<<112
N=27
def cents(n):return F(int(n),100)
def eye(d):return np.array([[int(i==j) for j in range(d)] for i in range(d)],dtype=object)
def fl(u):return (u.numerator*S)//u.denominator
def root(u):
    # Enclose sqrt(u) between m/S and (m+1)/S.
    assert type(u)==F and u>=0
    m=math.isqrt(u.numerator*S*S//u.denominator)
    assert m*m*u.denominator<=u.numerator*S*S<(m+1)**2*u.denominator
    return m
def inf(a):return max(map(int,abs(a).sum(axis=1)))
def ceil_div(x,d):return -((-x)//d)
class Box:
    # Exact target has each component within e/S of M/S.
    def __init__(self,M,e=0):
        assert M.dtype==object and type(e)==int and e>=0
        assert M.ndim==2 and all(type(v)==int for v in M.flat)
        self.m=M;self.e=e
    def T(self):return Box(self.m.T,self.e)
    def __add__(self,y):return Box(self.m+y.m,self.e+y.e)
    def __sub__(self,y):return Box(self.m-y.m,self.e+y.e)
    def scale(self,n,d=1):
        assert d>=1
        rem=0 if d==1 else 1
        return Box((n*self.m)//d,ceil_div(abs(n)*self.e,d)+rem)
    def __matmul__(self,y):
        k=self.m.shape[1]
        rad=inf(self.m)*y.e+inf(y.m.T)*self.e+k*self.e*y.e
        return Box((self.m@y.m)//S,ceil_div(rad,S)+1)
    def upper(self):
        return F(inf(self.m)+self.m.shape[1]*self.e,S)
    def asfloat(self):
        return self.m.astype('float64')/float(S)
    def block(self,i,j):
        return Box(self.m[i*N:(i+1)*N,j*N:(j+1)*N],self.e)
def diagroot(values):
    return Box(np.diag(np.array([root(x) for x in values],dtype=object)),1)
def cay(i,gap):
    # Rephase basis q by i^q on each of the three axes. K is then real.
    J=0*eye(3);J[(i+2)%3,(i+1)%3]=1;J=J-J.T
    L=0*eye(3);L[0,1]=L[1,2]=-1;L=L+L.T
    V=eye(1)
    for j in range(3):V=np.kron(V,L if i==j else eye(3))
    X=np.kron(J,V)
    assert np.array_equal(X@X@X,-2*X)
    # A=X/(8*gap). (I+A)/(I-A) = I + 2(A+A^2)/(1+2/(8 gap)^2).
    a=1/(8*gap);r=2/(1+2*a*a)
    m=eye(3*N)+X*(r*a)+(X@X)*(r*a*a)
    return Box(np.array([[fl(x) for x in q] for q in m],dtype=object),1)
class Independent:
    def __init__(self):
        ctr=[[131,149,165],[127,115,138],[119,123,113]]
        gap=[32,27,37]
        cfg=list(product((-1,0,1),repeat=3))
        E=[[[cents(ctr[x][i]+gap[x]*q[i]*int(i==x)) for i in range(3)] for q in cfg] for x in range(3)]
        V=[[math.prod(t) for t in row] for row in E]
        self.g=[[[V[x][q]/u**2 for u in e] for q,e in enumerate(row)] for x,row in enumerate(E)]
        self.E=E;self.vol=[diagroot(v) for v in V]
        self.U={};I=Box(eye(3*N)*S)
        c=[cay(i,cents(gap[i])) for i in range(3)]
        for x,i in product(range(3),repeat=2):
            y=(x+int(i==0))%3
            B=self.neutral(x,i)
            for sign in (-1,1):
                r=c[i] if sign>0 else c[i].T()
                self.U[x,i,sign]=(r if x==i else I)@B@(r if y==i else I)
    def neutral(self,x,i):
        # Only the x derivative is present. At i=0 the overlap is positive diagonal.
        M=eye(3*N)*S
        if not i:return Box(M)
        for q in range(N):
            u=(self.g[(x+1)%3][q][i]-self.g[(x-1)%3][q][i])/(4*self.E[x][q][3-i])
            a=q;b=i*N+q
            M[a,a]=M[b,b]=root(1/(1+u*u))
            M[b,a]=(1 if u>=0 else -1)*root(u*u/(1+u*u))
            M[a,b]=-M[b,a]
        return Box(M,1)
    def link(self,x,i,s,a):
        return self.U[x,i,s] if a==1 else self.U[(x-int(i==0))%3,i,s].T()
    def gravity(self,x):
        H=Box(0*eye(N))
        for j in range(3):
            g=diagroot([row[j] for row in self.g[x]])
            i,l=(j+1)%3,(j+2)%3
            for a,b,s in product((-1,1),repeat=3):
                A=self.link(x,i,s,a)@self.link((x+a*int(i==0))%3,l,-s,b)
                B=self.link(x,l,-s,b)@self.link((x+b*int(l==0))%3,i,s,a)
                W=A@B.T()
                H=H+(g@(W.block(l,i)-W.block(i,l))).scale(a*b)
        return (H+H.T()).scale(1,32)
def stack(parts):return Box(np.vstack([p.m for p in parts]),max(p.e for p in parts))
def trial():
    z=Independent()
    M=[(z.vol[x]@z.gravity(x)).scale(-2) for x in range(3)]
    A=stack([u@v-v@u for u,v in combinations(M,2)])
    # The following inverse need not be accurate. Test this particular rounded
    # matrix using integer enclosures before drawing a rank conclusion.
    left=np.linalg.pinv(A.asfloat())
    B=Box(np.array([[fl(F.from_float(float(x))) for x in row] for row in left],dtype=object))
    err=(Box(eye(N)*S)-B@A).upper()
    assert err<1
    c=(1-err)/B.upper()
    m=max(x.upper() for x in M)
    vmax=max(v.upper() for v in z.vol)
    r=F(1)
    while (4*m+2*r)*r>=c:r/=2
    # Strict outward simplifications with denominator 10^6.
    mu=F(math.ceil(m*10**6),10**6)
    vu=F(math.ceil(vmax*10**6),10**6)
    lo=F(math.floor(c*10**6),10**6)
    assert (4*mu+2*r)*r<lo
    bound=r*r/(4*vu*vu*N)
    assert err<F(1,10**8)
    print('PROOF',str(mu),str(vu),str(lo),str(r),str(bound),flush=True)
    return M,dict(bits=112,shape=list(A.m.shape),entry_radius_numerator=A.e,
        inverse_error_upper=str(err),left_norm_upper=str(B.upper()),coercivity_lower=str(lo),
        max_local_norm_upper=str(mu),volume_upper=str(vu),residual_floor=str(r),
        squared_H_floor=str(bound))
def compare(M):
    # Outside the certificate. Rebuild with complex shifts and full polar SVD.
    import quantum_core as qc
    old=qc.chain()
    phase=np.array([1j**sum(t) for t in product(range(3),repeat=3)])
    e=0.
    for i,x in enumerate(M):
        mat=-2*old.v[i,:,None]*old.sectors(i)[0]
        e=max(e,float(abs(phase.conj()[:,None]*mat*phase[None,:]-x.asfloat()).max()))
    assert e<1.e-10
    return e
if __name__=='__main__':
    if Path('enclosure.json').exists():raise FileExistsError("Use a fresh folder")
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print("ENCLOSURE",os.getpid(),flush=True)
    M,result=trial()
    result['float_crosscheck_only']=compare(M)
    save('enclosure',result,('quantum_core.py',))
