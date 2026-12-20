"""Retain a dynamical scalar at all three sites, including spatial gradients.
Rigorous box arithmetic for the original three geometry modes. The larger
geometry-only diagnostics in this file use ordinary floating point.
"""
from enclosure import *
import quantum_core as qc
from scipy.linalg import svdvals
import gc

def extend(A,s):
    return Box(np.kron(A.m,eye(s)),A.e)
def matter_block(mask,M,E):
    # At one site p^2 = P/(4 delta^2). Preserve the intermediate states before
    # restricting the squared matrix to the {0} or {-1,+1} subspace.
    F0=np.array([[1,0,-1],[0,2,0],[-1,0,1]],dtype=object)
    states=[(-1,1) if b=='1' else (0,) for b in mask]
    choices=list(product(*states))
    size=len(choices);d0=size*N
    A=[extend(v,size) for v in M]
    P=[];U=[]
    for i in range(3):
        D=eye(N)
        for j,vec in enumerate(states):
            use=[q+1 for q in vec]
            D=np.kron(D,F0[np.ix_(use,use)] if i==j else eye(len(vec)))
        P.append(Box(D*(S//4)))
        vals=[fl(e*e*F((q[(i+1)%3]-q[(i+2)%3])**2,4)) for e in E[i] for q in choices]
        U.append(Box(np.diag(np.array(vals,dtype=object)),1))
    # M_i(delta,c) = A_i - P_i/delta^2 - c^2 delta^2 U_i.
    # P_i commute across sites and with all A_j. All U_i are diagonal.
    def comm(a,b):return a@b-b@a
    C=[];B=[];J=[]
    for i,j in combinations(range(3),2):
        C.append(extend(comm(M[i],M[j]),size))
        B.append(comm(A[j],U[i])-comm(A[i],U[j]))
        J.append(comm(P[i],U[j])-comm(P[j],U[i]))
    C=stack(C);B=stack(B);J=stack(J)
    sz=eye(d0)*S
    I=Box(sz)
    def pick(x):
        return Box(np.array([[fl(F.from_float(float(y))) for y in row] for row in x],dtype=object))
    # Left inverse suppressing both perturbations if their ranges permit it.
    v=np.column_stack([q.asfloat() for q in (C,B,J)])
    y=np.linalg.pinv(v,rcond=1.e-10)[:d0]
    err=np.linalg.norm(y@v[:,:d0]-np.eye(d0),np.inf)
    if err<.001:
        L=pick(y)
        r0=(I-L@C).upper();r1=(L@B).upper();r2=(L@J).upper()
        if r0+r1+r2<F(1,2):
            power=0
            while power<12 and r0+10**(power+1)*(r1+r2)<F(1,2):power+=1
            bound=r0+10**power*(r1+r2)
            return [mask,d0,'origin',power,math.ceil(bound*10**10)]
    # Even if simultaneous cancellation is unavailable, certify a neighborhood of (1,1).
    W=C+B+J
    L=pick(np.linalg.pinv(W.asfloat()))
    r0=(I-L@W).upper()
    r1=(L@B).upper();r2=(L@J).upper()
    assert r0<F(1,2)
    power=0
    while r0+F(1,10**power)*(r1+r2)>=F(1,2):power+=1
    bound=r0+F(1,10**power)*(r1+r2)
    return [mask,d0,'unit',-power,math.ceil(bound*10**10)]
def scalar_test():
    z=Independent()
    M=[(z.vol[x]@z.gravity(x)).scale(-2) for x in range(3)]
    rows=[]
    for i in range(8):
        mark=format(i,'03b')
        res=matter_block(mark,M,[[t[0] for t in x] for x in z.E])
        print('SUB',*res,round(time.perf_counter()-t0,2),flush=True)
        rows.append(res)
    assert sum(q[1] for q in rows)==729
    return rows
def diagnostic(m):
    ctr=[[1.31,1.49,1.65],[1.27,1.15,1.38],[1.19,1.23,1.13]]
    moves=[(0,0,.32),(1,1,.27),(2,2,.37),(0,1,.24),(2,0,.29),(1,2,.31),
           (0,2,.22),(1,0,.28),(2,1,.21)]
    # The first five independent modes use three values apiece.
    return measure(qc.Strip(ctr,moves[:m]),m,3)
def measure(c,m,d):
    # Single sign and its conjugate suffice, so we need only the opposite sector.
    H=[-c.v[i,:,None]*(c.action(i,1,-1)+c.action(i,-1,1)) for i in range(3)]
    assert max(np.abs(a.imag).max() for a in H)<1.e-11
    h=[q.real for q in H]
    s=svdvals(np.vstack([a@b-b@a for a,b in combinations(h,2)]))
    return [m,d,c.D,int((s>s[0]*1.e-10).sum()),float(s[-1]),float(s[0])]

def sparse_trial(m,d):
    from scipy import sparse as sp
    ctr=np.array([[1.31,1.49,1.65],[1.27,1.15,1.38],[1.19,1.23,1.13]])
    moves=[(0,0,.32),(1,1,.27),(2,2,.37),(0,1,.24),(2,0,.29),(1,2,.31),
           (0,2,.22),(1,0,.28),(2,1,.21)][:m]
    n=d**m
    coords=np.array(list(product(range(d),repeat=m)))-(d-1)*.5
    E=np.broadcast_to(ctr[:,None,:],(3,n,3)).copy()
    big=sp.eye(3*n,format='csr')
    R={}
    for k,(x,i,gap) in enumerate(moves):
        E[x,:,i]+=gap*coords[:,k]
        Z=sp.diags([-1.,-1.],[-1,1],shape=(d,d))
        K=sp.kron(sp.eye(d**k),sp.kron(Z,sp.eye(d**(m-k-1))))
        X=sp.kron(sp.csr_matrix(qc.skew(i)),K,format='csr')
        a=1/(8*gap)
        assert d in (2,3)
        R[x,i]=big+2/(1+(d-1)*a*a)*(a*X+a*a*(X@X))
    vol=np.sqrt(E.prod(-1));e=vol[...,None]/E
    U={}
    for x,i in product(range(3),repeat=2):
        y=(x+int(i==0))%3
        B=big
        if i:
            v=(e[(x+1)%3,:,i]**2-e[(x-1)%3,:,i]**2)/(4*E[x,:,3-i])
            c=1/np.sqrt(1+v*v)
            l=[[None]*3 for _ in range(3)]
            for j in range(3):l[j][j]=sp.diags(c) if j in (0,i) else sp.eye(n)
            l[i][0]=sp.diags(v*c);l[0][i]=-l[i][0]
            B=sp.bmat(l,format='csr')
        for s in (-1,1):
            P=R.get((x,i),big);Q=R.get((y,i),big)
            U[x,i,s]=((P@B@Q) if s==1 else (P.T@B@Q.T)).tocsr()
    def link(x,i,s,a):
        return U[x,i,s] if a==1 else U[(x-int(i==0))%3,i,s].T
    def axis(i):return slice(i*n,(i+1)*n)
    H=[]
    for x in range(3):
        h=sp.csr_matrix((n,n))
        for j in range(3):
            i,l=qc.cyclic(j)
            w=sp.diags(e[x,:,j])
            for a,b,s in product((-1,1),repeat=3):
                A=link(x,i,s,a)@link((x+a*int(i==0))%3,l,-s,b)
                B=link(x,l,-s,b)@link((x+b*int(l==0))%3,i,s,a)
                W=(A@B.T).tocsr()
                h=h+(a*b)*(w@(W[axis(l),axis(i)]-W[axis(i),axis(l)]))
        H.append(-vol[x,:,None]*(h+h.T).toarray()/16)
    s=svdvals(np.vstack([a@b-b@a for a,b in combinations(H,2)]))
    return [m,d,n,int((s>s[0]*1.e-10).sum()),float(s[-1]),float(s[0])]
if __name__=='__main__':
    if Path('mattercheck.json').exists():raise FileExistsError("Fresh directory required")
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    print('MATTER',os.getpid(),flush=True)
    rows=scalar_test()
    gc.collect()
    out=[]
    for m,d in [(3,3),(4,3),(5,3),(6,3),(9,2)]:
        z=sparse_trial(m,d)
        if m<=4:
            dense=diagnostic(m)
            assert np.max(abs(np.array(z)-np.array(dense)))<1.e-9
        print('MORE',*z,flush=True)
        out.append(z)
    save("mattercheck",dict(subspaces=rows,larger=out,
           subfields=['nonzero_mask','dimension','box_center','log10_halfwidth','error_times_1e10_ceiling'],
           extra=['modes','values','dimension','numerical_rank','min_sv','max_sv']),
           ('enclosure.py','quantum_core.py'))
