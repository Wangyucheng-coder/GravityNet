"""An unprojected local exchange model, including the quantum source.
The determinant tensor is a test vector only, never used to assemble a coupling.
"""
from relay_core import *
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh

def colors(d,on):
    if d==3: # an empty probe or an internal pair, with multiplicities 2 and 1
        old=[0]*3; new=[0,0,int(on)]
    elif d==6: # index 3*a+m. a=0,1 and m=empty, AB or PA
        old=[];new=[]
        for a,m in itertools.product(range(2),range(3)):
            o=a if (not on or m==2) else int(m==1)
            n=int(m!=0) if on else a
            old.append(o);new.append(n)
    else: raise ValueError
    return np.array(old),np.array(new)
def anti(d):
    w=np.zeros([d]*d)
    for p in itertools.permutations(range(d)):
        parity=sum(p[i]>p[j] for i,j in itertools.combinations(range(d),2))%2
        w[p]=(-1)**parity
    return w/np.linalg.norm(w.ravel())
def parts(d,on,tag):
    m,n=colors(d,on)
    O=np.diag(1-2*m);Y=np.diag(1-2*n)
    # No trace of these matrices, target field or state enters the Hamiltonian.
    R=np.roll(np.eye(d),1+tag%(d-1),axis=0)
    T=O@R;V=R.T@Y
    assert np.all(T.diagonal()==0) and np.all(V.diagonal()==0)
    return T,V
def embed(d,pairs):
    A=sp.csr_matrix([[1.]])
    for j in range(d):A=sp.kron(A,pairs.get(j,np.eye(d)),format='csr')
    return A
def swap(d,i,j):
    p=np.arange(d**d).reshape([d]*d).swapaxes(i,j).ravel()
    return sp.csr_matrix((np.ones(len(p)),(p,np.arange(len(p)))),shape=(len(p),len(p)))
def exchange(d):
    return sum((sp.eye(d**d,format='csr')+swap(d,i,j))*.5
               for i,j in itertools.combinations(range(d),2))
def label_op(d,on,s,omit=False,trivial=False):
    T,V=parts(d,on,s)
    if trivial:
        # Ignore both incidence signs only on this bond.
        T=np.roll(np.eye(d),1+s%(d-1),axis=0);V=T.T
    raw=sum(kin for kin in (embed(d,{i:T,j:V})
            for i,j in itertools.permutations(range(d),2) if not (omit and i==0 and j==1)))
    return -(raw+raw.T)/(2*d)
def full(d,terms,J,source_tunnel=0.,bad=-1):
    H=J*sp.kron(exchange(d),sp.eye(16),format='csr')
    H+=sp.kron(sp.eye(d**d),k(source_tunnel*X,np.eye(8)),format='csr')
    for s,(w,A,B) in enumerate(terms):
        for on in [0,1]:
            link=label_op(d,on,s,trivial=(bad==s))
            proj=np.diag([1-on,on])
            H+=sp.kron(link,k(proj,w*A@B),format='csr')
    return H
def expected(d,terms,tunnel):
    r=[]
    for a in (0,1):
        old,new=colors(d,a);z=1-2*(new-old)
        assert np.all(abs(z)==1)
        r.append(float(np.mean(z)))
    return k(np.diag(r),bare(terms))+k(X*tunnel,np.eye(8))
def dense():
    d=3;J=18.;terms=matter(.22);out=[]
    vec=anti(d).ravel()
    proj=k(vec[:,None],np.eye(16))
    for tunnel in [0.,.37]:
        h=full(d,terms,J,tunnel).toarray()
        assert not np.any(h!=h.T)
        ref=expected(d,terms,tunnel)
        direct=float(norm(h@proj-proj@ref,2))
        e=eigh(h,eigvals_only=True);w=eigh(ref,eigvals_only=True)
        err=max(abs(e[:16]-w))
        assert err<1.e-10 and direct<1.e-11
        margin=J*d/2-2*((d-1)*sum(abs(q[0]) for q in terms)+abs(tunnel))
        assert e[16]-e[15]>=margin-1.e-10 and margin>0
        out.append([tunnel,len(h),float(err),direct,float(e[16]-e[15]),margin])
    return out
def six():
    d=6;J=18.;terms=matter(.22)
    vec=anti(d).ravel()
    # Exact permutation weights in the color readout.
    probs=(vec.reshape((d,-1))**2).sum(axis=1)
    assert np.max(abs(probs-1/d))<1.e-13
    old,new=colors(d,1)
    counts=np.bincount(old*2+new,minlength=4)
    assert counts.tolist()==[2,1,0,3]
    K=exchange(d)
    zero=float(norm(K@vec)); assert zero<1e-12
    rate=float(np.mean(1-2*(new-old)))
    ctrl=[];bad=[]
    for j in range(len(terms)):
        T,V=parts(d,1,j)
        C=label_op(d,True,j)
        err=norm(C@vec-rate*vec)
        ctrl.append([float(err),float(norm(label_op(d,False,j)@vec-vec))])
        assert max(ctrl[-1])<1e-11
        # One ordered pair is missing. Keep the same microscopic coefficient.
        v=label_op(d,True,j,omit=True)@vec
        bad.append([float(vec@v),float(norm(v-(vec@v)*vec))])
        assert bad[-1][1]>1.e-3
        del C
    w=eigh(bare(terms),eigvals_only=True)
    dev=eigh(rate*bare(terms),eigvals_only=True)
    gap=float(dev[4]-dev[3])
    expected_gap=rate*(math.sqrt(1+8*.22**2)-1)
    assert abs(gap-expected_gap)<1.e-12
    leakterm=terms[3];badH=rate*bare(terms)+(1-rate)*leakterm[0]*(leakterm[1]@leakterm[2])
    B=eigh(badH,eigvals_only=True)
    # Uniform local lower bound using the complete exchange graph.
    threshold=J*d/2-2*((d-1)*sum(abs(x[0]) for x in terms)+.37)
    assert threshold>0
    return dict(colors=d,dimension_with_source=d**d*16,sign=rate,counts=counts.tolist(),
        fast_ground_error=zero,channel_residuals=ctrl,omission_response=bad,
        spectral_isolation_lower=float(threshold),projected_gap=gap,vacuum_gap=float(w[4]-w[3]),
        bypass_gap=float(B[4]-B[3]))
def main():
    if Path("exchange.json").exists():raise FileExistsError('Already complete')
    print("START_EX",os.getpid(),flush=True)
    save('exchange',dict(dense_columns=['source_tunnel','dim','eigenvalue_error','invariance_error','separation','bound'],
        small=dense(),large=six()))
if __name__=="__main__":main()
