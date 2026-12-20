"""A bulk Jacobi constraint and one local endpoint contact.
The assembled Hamiltonian contains no prescribed joint state.
"""
from fd import *
from scipy.linalg import eigh,eigh_tridiagonal
def grid(L):
    x=.75+np.arange(L+1)*(.5/L)
    w=(.5/L)/(2*x)
    c=2/(w[1:]+w[:-1])
    D=np.diff(np.eye(L+1),axis=0)
    A=(D.T*c)@D/np.sqrt(np.outer(w,w))/(100*L**2)
    return x,w,c,A
def assemble(L,side,variant='same'):
    x,w,c,A=grid(L)
    B=A.copy();n=L+1
    if variant=='reversed':B=B[::-1,::-1]
    if variant=='internal':
        j=L//2;T=np.zeros(n);T[j]=1/math.sqrt(w[j]);T[j+1]=-1/math.sqrt(w[j+1])
        B+=.1*c[j]*np.outer(T,T)/(100*L**2)
    if variant=='scaled':B*=1.17
    v=x**1.5
    s=1/np.sqrt(np.repeat(v,n))
    C=(s[:,None]*(np.kron(np.eye(n),B)-np.kron(A,np.eye(n))))*s[None,:]
    Q=np.eye(n)[side]
    diff=(Q[:,None]-Q[None,:]).ravel()
    H=C@C+np.diag(diff**2)
    return v,C,diff,H
def test(L):
    v,C,d,H=assemble(L,-1)
    n=L+1
    E,Z=eigh(H,subset_by_index=(0,2))
    state=Z[:,0]
    amp=state.reshape(n,n)
    exact=np.diag(np.sqrt(v/v.sum())).ravel()
    err=min(np.linalg.norm(state-exact),np.linalg.norm(state+exact))
    prob=amp**2
    conditional=peak(prob/prob.sum(0)[None,:]-np.eye(n))
    mix=sum(exact**2*np.diag(H))
    overlap=float(abs(np.dot(amp.diagonal()[1:],amp.diagonal()[:-1])))
    assert abs(E[0])<1e-11 and E[1]>1.e-10 and err<1.e-7 and mix>.001
    before=np.linalg.eigvalsh(C)
    assert np.count_nonzero(abs(before)<1.e-11)==n
    extras=[]
    for label in ('reversed','internal','scaled'):
        alt=assemble(L,-1,label)
        low=eigh(alt[3],eigvals_only=True,subset_by_index=(0,0))[0]
        extras.append(float(low))
        assert low>1.e-12
    return [L,n*n,n,float(E[0]),float(E[1]),float(err),conditional,float(mix),overlap,extras]
if __name__=='__main__':
    if Path('equalchain.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('EQUALCHAIN',os.getpid(),flush=True)
    rows=[]
    for L in (2,4,6,8,12,16,20,24):
        if time.perf_counter()-t0>205:raise TimeoutError()
        z=test(L);rows.append(z);print('PAIR',L,z[4],z[-1][1],flush=True)
    save('equalchain',dict(rows=rows,columns=['L','size','nullity_before_contact','lowest',
          'second','state_error','conditional_error','incoherent_energy','neighbor_coherence',
          'altered_minima'],altered=['reversed','one_bond','relative_scale']))
