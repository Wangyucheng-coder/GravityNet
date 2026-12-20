"""One Hamiltonian. Two-site diagnostic superposing the data, the local clock,
two pulse tests and a moving marker. The matrix is assembled independently.
"""
from fd import *
from scipy.linalg import eigh,expm,norm
from functools import reduce
from itertools import product
I=np.eye(2);X=np.array([[0.,1.],[1.,0.]]);Z=np.diag([1.,-1.])
k=np.kron
def tensor(*v):return reduce(k,v)
def dag(a):return a.conj().T
def control(h):
    q=0
    for i,H in enumerate(h):
        left=np.diag([1.,0.]);right=I-left
        def place(A):return k(A,I) if i==0 else k(I,A)
        U=k(place(left),expm(-.8j*H))+k(place(right),expm(-.8j*H/3))
        P=k(place((I+X)/2),I)
        q=q+P+U@P@dag(U)
    return q
def run(L,tau,seam=True,mix=True):
    h=[.27*Z+.13*I,.18*X+.07*Z+.03*I]
    a=[h[0],(2/3)*h[1]]
    Q=list(product(range(L+1),range(3)))
    R=[expm(-1j*t/L) for t in a];n=len(Q);D=4
    pairs=[]
    for i,(s,b) in enumerate(Q):
        if b:pairs.extend([(i,Q.index((s+1,b-1)),0)] if s<L else [])
        if b<2:pairs.append((i,Q.index((s,b+1)),1))
    # reduced fast sector, two counter variables, 2 labels, 4 marker positions,
    # two checking pairs and the measured qubit.
    J=160*2*(2+(L+1)**2)
    checks=control(h)
    H=k(np.eye(n*8),checks)
    mem=np.eye(4)
    M=(L+1)/tau**2
    def block(q,j,l):
        a=8*(q*8+l*4+j)
        return slice(a,a+8)
    def add(i,j,U,b):
        H[i,i]+=b*np.eye(8);H[j,j]+=b*np.eye(8)
        H[j,i]-=b*k(mem,U);H[i,j]-=b*k(mem,dag(U))
    for i,j,r in pairs:
        for l,t in product((0,1),range(D)):
            add(block(i,t,l),block(j,t,l),R[r],J/2)
    W=[]
    for l in (0,1):
        U=[expm(-1j*tau*h[0]),expm(-1j*tau*(-1)**l*h[1]),I]
        W.append([I,U[0],U[1]@U[0],U[1]@U[0]])
        for i,(s,b) in enumerate(Q):
            for j in range(3):add(block(i,j,l),block(i,j+1,l),U[j],M*D**3)
            if s==0 and seam:add(block(i,3,l),block(i,0,l),I,M*D)
    if mix:
        for i in range(n):add(block(i,0,0),block(i,0,1),I,M*D)
    assert norm(H-dag(H))<1.e-8
    e,Y=eigh(H,subset_by_index=(0,1))
    err=norm(H@Y-Y*e)
    assert err<1.e-6 and e[0]>-1.e-7
    # Build a comparison vector after assembly and spectral extraction.
    phi=np.array([1,1j])/math.sqrt(2.)
    spin=tensor(*([np.array([1.,-1.])/math.sqrt(2.)]*2))
    V=R[1]@R[0];vec=np.zeros(len(H),complex)
    for i,(s,b) in enumerate(Q):
        y=np.linalg.matrix_power(V,s)@phi
        if b==2:y=R[1]@y
        if b==0:y=R[0]@np.linalg.matrix_power(V,s-1)@phi
        for l,j in product((0,1),range(D)):
            vec[block(i,j,l)]=k(spin,W[l][j]@y)/math.sqrt(n*2*D)
    assert abs(norm(vec)-1.)<1.e-11
    up=float(np.vdot(vec,H@vec).real)
    assert up>=e[0]-1.e-8
    # Read the actual ground block, preserving the unobserved marker/edge registers.
    psi=Y[:,0].reshape(n,8,4,2)
    v=psi.reshape(L+1,3,8,4,2)
    root=v[0]/norm(v[0])
    probs=[];diffs=[]
    for s,g in enumerate(v):
        p=norm(g)**2
        reach=expm(-1j*(s/L)*sum(a))
        est=root@reach.T
        diffs.append(float(norm(g/math.sqrt(p)-est)))
        probs.append(float(p))
    return dict(L=L,tau=tau,seam=seam,mix=mix,dim=len(H),ground=float(e[0]),second=float(e[1]),
           error=float(err),upper=up,p_error=max(abs(x*(L+1)-1) for x in probs),
           trajectory=max(diffs),root=probs[0])
if __name__=='__main__':
    if Path('joined.json').exists():raise FileExistsError('New folder')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('JOINED',os.getpid(),flush=True)
    out=[]
    for v in [(2,.1),(4,.1),(8,.1),(4,.05),(4,.025),(4,.05,False,True),(4,.05,True,False)]:
        r=run(*v);out.append(r)
        print('BLOCK',v,r['ground'],r['upper'],flush=True)
    save('joined',dict(rows=out))
