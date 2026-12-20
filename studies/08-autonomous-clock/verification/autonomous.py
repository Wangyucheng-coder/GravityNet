"""A cyclic ordering of local pulses with nearest-neighbour counters.
Use the exact fast-singlet block and the mixed-occupation checking pairs.
No pre-computed physical solution is put into the Hamiltonian.
"""
from quantum_core import *
import math
from itertools import product

def good(u,v,edge,M):
    # edge=M-1 wraps from the last site to the first site.
    return (u-v if edge<M-1 else v-u) in (0,1)
def penalty(q):
    M=len(q)
    return sum(not good(q[i],q[(i+1)%M],i,M) for i in range(M))
def hops(q,L):
    M=len(q)
    for i in range(M):
        if q[i]>=L:continue
        prev=(i-1)%M;after=(i+1)%M
        if all(good(q[prev],k,prev,M) and good(k,q[after],i,M)
               for k in (q[i],q[i]+1)):
            r=list(q);r[i]+=1
            yield i,tuple(r)
def enumerate_path(m,L):
    qs=list(product(range(L+1),repeat=m))
    legal=[q for q in qs if penalty(q)==0]
    T=1+m*L
    assert len(legal)==T
    legal.sort(key=sum)
    graph=[]
    for q in qs:
        for i,r in hops(q,L):
            assert penalty(q)==penalty(r)
            if not penalty(q):
                j=legal.index(q)
                assert i==j%m and legal[j+1]==r
                graph.append((j,i))
    assert len(graph)==T-1
    A=np.zeros((T,T))
    for j,i in graph:
        A[j:j+2,j:j+2]+=.5*np.array([[1,-1],[-1,1]])
    vals=eigh(A,eigvals_only=True)
    assert max(abs(vals-(1-np.cos(np.arange(T)*np.pi/T))))<1.e-11
    return legal,sorted(graph),[m,L,len(qs),T,len(graph),float(vals[1]),float(T*T*vals[1])]
def net():
    c=chain()
    H=[c.sectors(i)[0] for i in range(3)]
    # Local scalar energy zero for a diagnostic with no joint kernel.
    return c,H

def controls(H,tau):
    d=len(H[0]);total=np.zeros((8*d,8*d),complex)
    for i,h in enumerate(H):
        def local(a):return tensor([a if j==i else np.eye(2) for j in range(3)])
        P=k(local(np.ones((2,2))/2),np.eye(d))
        ctrl=k(local(np.diag([1.,0.])),expm(-1j*tau*h))+k(local(np.diag([0.,1.])),expm(-1j*tau*h/3))
        total+=P+ctrl@P@adj(ctrl)
    return herm(total)
def joint(L):
    legal,graph,clock=enumerate_path(3,L)
    c,H=net()
    d=27;T=len(legal);D=d*8
    tau=.8
    assert max(norm(h,2) for h in H)*tau*2/3<math.pi
    check=controls(H,tau)
    J=T*T
    R=np.zeros((T*D,T*D),complex)
    # Approximate one sweep of unit duration divided by L; local source readings.
    rates=[1.,1/3,2/3]
    gates=[k(np.eye(8),expm(-1j*n*h/L)) for n,h in zip(rates,H)]
    for j,i in graph:
        left=slice(j*D,(j+1)*D);right=slice((j+1)*D,(j+2)*D)
        R[left,left]+=.5*np.eye(D);R[right,right]+=.5*np.eye(D)
        R[right,left]-=.5*gates[i];R[left,right]-=.5*adj(gates[i])
    # Diagonalize the combined Hamiltonian before constructing a history.
    Z=J*R+k(np.eye(T),check)
    E,V=eigh(Z,subset_by_index=[0,3])
    assert E[0]>0 and E[0]<1. and norm(Z@V-V*E,2)<1.e-9
    states=V[:,0].reshape(T,D)
    root=np.eye(D);back=[];U=[]
    for j in range(T):
        U.append(root)
        back.append(adj(root)@states[j])
        if j<T-1:root=gates[j%3]@root
    back=np.array(back)
    mean=back.mean(axis=0)
    basis=mean/norm(mean)
    path=np.array([u@basis for u in U])/math.sqrt(T)
    null=norm(R@path.ravel())
    checkavg=sum(np.vdot(x,check@x).real for x in path)
    assert null<1.e-10 and checkavg>=E[0]-1.e-10
    delta=float(max(norm(x-mean) for x in back)*math.sqrt(T))
    assert delta<=math.sqrt(2*E[0])+1.e-10
    w=np.sum(abs(states)**2,axis=1)
    def conditional(i,m):
        loc=[j for j,q in enumerate(legal) if q[i]==m]
        return float(w[loc].sum())
    probs=[[conditional(i,m) for m in range(L+1)] for i in range(3)]
    observable=c.C[0,:,0]-c.C[0,:,1]
    shears=[float(np.vdot(x,np.tile(observable,8)*x).real/u) for x,u in zip(states,w)]
    residual=float(norm((Z@V-V*E),2))
    return dict(L=L,legal_dim=len(Z),eig=E.tolist(),eigen_error=residual,
        history_energy=float(checkavg),propagation_null=float(null),back_deviation=delta,
        probability=w.tolist(),local_probabilities=probs,shear=shears,
        joint_leak=float(norm(states-path)))
def sweep():
    c,H=net()
    A=[n*h for n,h in zip((1.,1/3,2/3),H)]
    exact=expm(-1j*sum(A))
    rows=[]
    for L in (1,2,4,8,16,32,64,128):
        U=[expm(-1j*g/L) for g in A]
        f=np.linalg.matrix_power(U[2]@U[1]@U[0],L)
        rev=np.linalg.matrix_power(U[0]@U[1]@U[2],L)
        # Maximum phase-corrected norm error of the unitaries is not needed.
        bound=sum(norm(a@b-b@a,2) for a,b in itertools.combinations(A,2))/(2*L)
        err=norm(exact-f,2);r=norm(f-rev,2)
        assert err<bound+1.e-12
        rows.append(list(map(float,(L,err,r,bound))))
    return rows
if __name__=='__main__':
    if Path('autonomous.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('AUTO',os.getpid(),flush=True)
    clocks=[enumerate_path(n,L)[2] for n,L in [(3,2),(4,3),(6,4),(8,3)]]
    rows=[joint(L) for L in (1,2,3)]
    print('LOW',*[r['eig'][0] for r in rows],flush=True)
    save('autonomous',dict(clock_fields=['sites','sweeps','dimension','legal','edges','gap','scaled_gap'],
         clocks=clocks,combined=rows,order_fields=['sweeps','forward_error','reverse_difference','bound'],
         order=sweep()),('quantum_core.py',))
