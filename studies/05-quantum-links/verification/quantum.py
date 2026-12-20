"""Operator-level tests of the common-clock twist, scalar clock and neighboring constraints."""
from quantum_core import *

def ports(d):
    E=[np.outer(np.eye(d)[r],np.eye(d)[(r+1)%d]) for r in range(d)]
    def channel(m,n):
        return sum(tensor([m if q==a else n.T if q==b else np.eye(d) for q in range(d)])
             for a,b in itertools.permutations(range(d),2))
    return np.array([[channel(m,n) for n in E] for m in E])
def clock(b,t):
    x=np.sqrt([1.,b]);y=np.sqrt([1.,b,t])
    a,m=np.indices((2,3)).reshape(2,-1)
    w=k(x/norm(x),y/norm(y))
    old=w*(1-2*np.where(m==2,a,m==1))
    new=w*(1-2*(m>0))
    L=np.einsum('abij,mnkl->ambnikjl',ports(2),ports(3)).reshape(6,6,108,108)
    return herm(np.einsum('a,b,abij->ij',old,new,L))
def anti(d):
    v=np.zeros([d]*d)
    for p in itertools.permutations(range(d)):
        v[p]=(-1.)**sum(p[i]>p[j] for i,j in itertools.combinations(range(d),2))
    return v.ravel()/norm(v.ravel())
def hfull(cell,gravity,q2):
    opp,equal,_=gravity
    # Order ++,+-,-+,-- of the two direction carriers. Both addresses averaged.
    mask=k(np.diag([0.,1.,1.,0.]),np.eye(27))
    H=k(mask,opp)+k(np.eye(108)-mask,equal)+k(np.eye(108),cell.scalar(0,q2))
    W=sparse.csr_matrix(H)
    ans=[]
    for b,t in ((0.,0.),(.5,1.5)):
        B=sparse.kron(sparse.csr_matrix(clock(b,t)),sparse.eye(cell.D),format='csr')
        ans.append(.5*(B@W+W@B))
    return ans
def guard(h,tau):
    eye=np.eye(len(h))
    swap=np.eye(4)[[0,2,1,3]]
    P=k(.5*(np.eye(4)+swap),eye)
    U=k(np.diag([1.,1.,0.,0.]),expm(-1j*tau*h))+k(np.diag([0.,0.,1.,1.]),expm(-1j*tau*h/3))
    return P+U@P@adj(U)

def joint(cell,candidate,p2,psi,tau):
    a,b=hfull(cell,candidate,p2)
    state=k(anti(2),anti(3))
    src=k(state,psi)
    h=candidate[0]+cell.scalar(0,p2)
    ref=h@psi
    er=max(norm(a@src-k(state,ref)),norm(b@src-k(state,ref/3)))
    v=expm_multiply(1j*tau*a,src)
    w=expm_multiply(1j*tau*b,src)
    # Squared triplet amplitude after the inverse controlled pulse.
    defect=float(norm(v-w)/2)
    target=norm(expm(1j*tau*h)@psi-expm(1j*tau*h/3)@psi)/2
    assert er<1.e-10 and abs(defect-target)<1.e-10
    return dict(dim=len(src),action_error=float(er),guard_defect=defect)
def isolated():
    c=one();ops=c.sectors(0)
    g=ops[0]
    A=c.wave(0,g);lam,V=eigh(A)
    obs=c.C[0,:,0]-c.C[0,:,1]
    C=adj(V)@(obs[:,None]*V)
    pos=np.flatnonzero(lam>1.e-8)
    pairs=[(abs(C[i,j]),i,j) for i,j in itertools.combinations(pos,2) if abs(lam[i]-lam[j])>1.e-6]
    amplitude,i,j=max(pairs)
    assert amplitude>1.e-5
    rates=np.sqrt(lam[[i,j]])
    psi=np.sqrt(c.v[0])*V[:,j];psi/=norm(psi)
    h=g+c.scalar(0,lam[j])
    z,Q=eigh(h)
    scale=max(abs(z));tau=.6/(1+scale)
    er=norm(h@psi)
    parent=guard(h,tau)
    e=eigh(parent,eigvals_only=True)
    want=np.sort(np.r_[np.full(2*c.D,2.),1-np.abs(np.cos(tau*z/3)),1+np.abs(np.cos(tau*z/3))])
    assert er<1.e-10 and max(abs(e-want))<1.e-10
    # Check the entire observable cycle independently in the physical u basis.
    tauhalf=math.pi/(rates[1]-rates[0])
    def signal(time0):
        u=V[:,[i,j]]@(np.exp(-1j*rates*time0)*[1,np.exp(-1j*np.angle(C[i,j]))])/math.sqrt(2.)
        return float(np.vdot(u,obs*u).real)
    high=signal(0.);low=signal(tauhalf)
    assert abs(high-low-2*amplitude)<1.e-10
    on=joint(c,ops,lam[j],psi,tau)
    off=joint(c,ops,lam[j]+.21,psi,tau)
    assert on['guard_defect']<1.e-10 and off['guard_defect']>1.e-5
    # Tune a duration to a NONZERO eigenvalue. A second duration removes that alias.
    idx=np.argmax(abs(z));alias=3*math.pi/scale;bad=k(anti(2),Q[:,idx])
    wrap=norm(guard(h,alias)@bad)
    extra=norm(guard(h,alias*math.sqrt(2))@bad)
    assert wrap<1.e-10 and extra>.1
    return dict(D=c.D,unitary=c.unit,positive=len(pos),labels=[int(i),int(j)],frequencies=rates.tolist(),
       half_period=tauhalf,shear=[low,high],matrix_element=float(amplitude),residual=float(er),
       lap=tau,parent_spectrum_error=float(max(abs(e-want))),parent_zero_count=int(sum(abs(e)<1.e-11)),
       on=on,off=off,alias=[float(z[idx]),alias,float(wrap),float(extra)],leak_before_average=ops[2])
def triple():
    c=chain();terms=[c.sectors(x) for x in range(c.n)]
    g=[h[0] for h in terms]
    test=[-2*c.v[x,:,None]*u for x,u in enumerate(g)]
    mat=np.vstack([a@b-b@a for a,b in itertools.combinations(test,2)])
    s=svdvals(mat)
    return dict(D=c.D,unitary=c.unit,prior_leak=[h[2] for h in terms],
       comm_shape=list(mat.shape),comm_max=float(s[0]),comm_min=float(s[-1]),
       rank=int(sum(s>1.e-10*s[0])),norms=[float(norm(M,2)) for M in test])
if __name__=='__main__':
    if Path('quantum.json').exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('QUANTUM',os.getpid(),flush=True)
    a=isolated();b=triple()
    print('ONE',a['positive'],a['residual'],a['shear'],flush=True)
    print('THREE',b['rank'],b['comm_min'],b['comm_max'],flush=True)
    save('quantum',dict(homogeneous=a,three=b),('quantum_core.py',))
