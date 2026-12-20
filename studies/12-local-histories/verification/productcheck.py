"""Sharper root/bulk comparison and fiber test. Root + (M-1) edge sites."""
from transport import *
from scipy.linalg import eigh
def normscale(M,L):return M*((L+1)**2+M)
def local_swap():
    # One ordered move for each adjacent pair of states in a fixed-sum sector.
    # With 3 by 3 local states each nontrivial sector is a two- or three-path.
    from fractions import Fraction
    for size in (2,3):
        # Exact integer quadratic form check using the independent path increments.
        # With differences x and y the failure term for size=3 is 2(x-y)^2.
        from sympy import symbols,expand
        x,y=symbols('x y')
        v=[0,x,x+y][:size]
        err=4*sum((a-b)**2 for a,b in zip(v,v[1:]))-sum((a-b)**2 for a,b in zip(v,v[::-1]))
        assert expand(err-(2*x*x if size==2 else 2*(x-y)**2))==0
def compare(M,L):
    cap,Q,index,E=clock(M,L)
    n=len(Q)
    # Reconstruct every virtual single-site increment by legal adjacent swaps.
    physical={tuple(sorted([i,j])) for i,j,_ in E}
    def increment(c,i):
        assert c[i]<cap[i]
        if i==0:
            if c[1]==0:increment(c,1);single(c,0)
            else:single(c,0);increment(c,1)
        else:
            for k in range(i,M-1):swap(c,k)
            single(c,M-1)
            for k in range(M-2,i-1,-1):swap(c,k)
    def swap(c,k):
        u,v=c[k:k+2]
        for _ in range(abs(u-v)):single(c,k,1 if v>u else -1)
        assert c[k:k+2]==[v,u]
    def single(c,k,z=1):
        u=index[tuple(c)]
        c[k]+=z
        if k+1<M:c[k+1]-=z
        assert tuple(sorted([u,index[tuple(c)]])) in physical
    for q in Q:
        for i in range(M):
            if q[i]<cap[i]:
                c=list(q);increment(c,i)
                c[i]-=1
                assert tuple(c)==q
    a,b,_=np.array(E).T
    j=np.arange(len(E))
    X=sp.csr_matrix((np.r_[np.ones(len(j)),-np.ones(len(j))],(np.r_[j,j],np.r_[a,b])),shape=(len(j),n))
    A=X.T@X
    z=np.array([sum(heights(q)) for q in Q],dtype=float)
    z-=z.mean()
    assert max(abs(abs(X@z)-1))<1e-10
    variance=M*M*L*(L+2)/12+(M-1)*M*(2*M-1)/9
    assert abs((z@z)/n-variance)<1.e-9
    scale=normscale(M,L)
    ratio=float((z@(A@z))/(2*(z@z)))
    if n<=700:
        w,Y=eigh(A.toarray())
        gap=float(w[1]/2)
        # Sharp fiber constant on mean-zero functions for the UNHALVED edge form.
        B=Y[:,1:]/np.sqrt(w[1:])
        t=3**(M-1)
        fiber=max(float((L+1)*np.linalg.eigvalsh(Z@Z.T)[-1]) for Z in np.split(B,L+1))
        assert fiber<=160*scale
    else:
        gap=float(eigsh(.5*A,k=2,which='SA',v0=np.random.default_rng(71).normal(size=n),
                  tol=1.e-10,return_eigenvectors=False).max())
        fiber=None
    assert 1/(32*scale)<=gap<=ratio+1.e-11 and ratio<=8/scale
    return [M,L,n,scale,gap,ratio,gap*scale,fiber]
if __name__=='__main__':
    if Path('productcheck.json').exists():raise FileExistsError('Fresh folder')
    if psutil.virtual_memory().available<2*2**30:raise MemoryError()
    print("COMPARE",os.getpid(),flush=True)
    local_swap()
    out=[]
    for n,L in [(2,2),(3,4),(4,4),(5,4),(6,4),(7,4),(8,4),(4,8),(4,16),(4,32),(4,64)]:
        r=compare(n,L);out.append(r)
        print(n,L,*['%.6g'%u for u in r[4:7]],flush=True)
    save('productcheck',dict(columns=['M','L','dimension','scale','gap','rayleigh','scaled_gap','max_fiber'],rows=out),('transport.py',))
