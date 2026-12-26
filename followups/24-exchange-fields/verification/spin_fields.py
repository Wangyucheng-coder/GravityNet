"""Exact finite-block checks of the collective field construction."""
from triple_cell import record, np, norm, math, itertools
from scipy import sparse as sp
from functools import lru_cache


def ladder(m, size, correction):
    z=np.arange(1,size)
    val=np.sqrt(z)
    if m is not None:
        if m<size-1:
            raise ValueError("occupation range exceeds physical dimension")
        x=(z-1)/m
        val*=np.sqrt(1-x)
        if correction==1:
            val*=1+.5*x
        if correction==2:
            val*=1+.5*x+.375*x**2
    return np.diag(val,1)


def oscillator(m,size,correction):
    a=ladder(m,size,correction)
    return (a+a.T)/np.sqrt(2.), (a-a.T)/(1j*np.sqrt(2.))


def all_qubits(m):
    # There are no excluded spin configurations in this construction check.
    n=2**m
    pop=np.array([bin(i).count("1") for i in range(n)])
    e=np.zeros((n,m+1))
    e[np.arange(n),pop]=1
    e/=np.linalg.norm(e,axis=0)
    row=[]
    col=[]
    for k in range(n):
        for j in range(m):
            if (k >> j) & 1:
                row.append(k-(1<<j))
                col.append(k)
    a=sp.csr_matrix((np.ones(len(row))/np.sqrt(m),(row,col)),shape=(n,n))
    swaps=sum((sp.eye(n,format='csr')-sp.eye(n,format='csr')[
        [i if (i>>j & 1)==(i>>(j+1) & 1) else i^(3<<j) for i in range(n)]])
        for j in range(m-1))
    bare=norm(a @ e-e @ ladder(m,m+1,0))
    first=norm((1+pop[:,None]/(2*m))*(a @ e)-e @ ladder(m,m+1,1))
    assert max(bare,first,norm(swaps @ e))<1e-11
    eig=np.linalg.eigvalsh(swaps.toarray())
    assert np.count_nonzero(abs(eig)<1e-9)==m+1
    gap=float(eig[m+1])
    assert abs(gap-2*(1-np.cos(np.pi/m)))<1e-10
    return dict(m=m,dimension=n,symmetric_dimension=m+1,lowering_error=bare,
                number_corrected_error=first,swap_gap=gap)


def kron3(a,b,c):
    return sp.kron(a,sp.kron(b,c,format="csr"),format="csr")


def low_indices(size,k):
    return np.array([i*size**2+j*size+l for i in range(k+1)
                     for j in range(k-i+1) for l in range(k-i-j+1)])


def scalar(m,correction):
    # At most 4 ladder factors, input total occupancy <= 3. Eight levels suffice.
    size=8
    q,p=oscillator(m,size,correction)
    def site(a,i):
        return kron3(*[a if k==i else np.eye(size) for k in range(3)])
    x=[site(q,i) for i in range(3)]
    y=[site(p,i) for i in range(3)]
    fields=[]
    for i in range(3):
        slope=(x[(i+1)%3]-x[(i-1)%3])/np.sqrt(3)
        fields.append((.5*(y[i] @ y[i]+slope @ slope),.5*(y[i] @ slope+slope @ y[i])))
    def build(j,k):
        return sum(z[j]*a for z,a in zip(fields,k))
    h=build(0,[1.,.5,.75])
    t=build(0,[.25,1.,-.6])
    d=build(1,[.3,-.4,.8])
    l=build(1,[1.,-.2,.1])
    indices=low_indices(size,3)
    def apply(a):
        return a[:,indices].toarray()
    return [apply(h),*[(a @ apply(b)-b @ apply(a))/1j for a,b in [(h,t),(d,h),(d,l)]]]


def gravity(m,correction):
    # Diagonal homogeneous metric sector and the independent volume term.
    # One product has 19 letters in total, but only the first axis reaches 9.
    size=12
    q,p=oscillator(m,size,correction)
    ell=.19
    q=np.eye(size)+ell*q
    p=p/ell
    @lru_cache(None)
    def sym(i,j):
        if i+j==0:
            return np.eye(size)
        a=i*(q @ sym(i-1,j)) if i else 0.
        b=j*(p @ sym(i,j-1)) if j else 0.
        return (a+b)/(i+j)
    def term(qdeg,pdeg):
        return kron3(*(sym(a,b) for a,b in zip(qdeg,pdeg)))
    T=0
    for i in range(3):
        for j in range(3):
            pdeg=[int(k==i)+int(k==j) for k in range(3)]
            T=T+(.5 if i==j else -.5)*term([2+a for a in pdeg],pdeg)
    V=term([3]*3,[0]*3)
    ix=low_indices(size,2)
    kt=T[:,ix].toarray()
    vt=V[:,ix].toarray()
    return [kt,(T @ vt-V @ kt)/1j]


def run():
    checks=[all_qubits(m) for m in (3,5,8)]
    boson=scalar(None,0)+gravity(None,0)
    denominators=[norm(v) for v in boson]
    assert min(denominators)>.05
    data=[]
    for m in (16,32,64,128,256):
        for corr in (0,1,2):
            spin=scalar(m,corr)+gravity(m,corr)
            rel=[norm(a-b)/s for a,b,s in zip(spin,boson,denominators)]
            data.append(dict(m=m,correction=corr,relative=rel))
    for i in range(3):
        group=[x for x in data if x["correction"]==i]
        assert all(max(a["relative"])>max(b["relative"]) for a,b in zip(group,group[1:]))
    assert max(data[-1]["relative"])<1.e-4
    return dict(qubit_controls=checks, order=["scalar_H","CC","DC","DD","diagonal_T","TV"],
                input_total_limits=[3,2],levels_per_mode=[8,12],reference_norms=denominators,values=data)


if __name__=='__main__':
    record(run)
