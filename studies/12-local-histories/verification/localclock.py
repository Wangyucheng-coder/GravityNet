"""Compare a combined two-state diagnostic and full 27-state trial histories.
Units T=hbar=1. Counter paths are not prescribed when assembling the operator.
"""
from transport import *
from quantum_core import chain,adj,norm,expm,eigh,k,tensor,herm
def gates(h):
    return [a*x for a,x in zip((1.,1/3,2/3),h)]
def checks(h,tau=.8):
    d=len(h[0]);H=np.zeros((8*d,8*d),complex)
    for i,g in enumerate(h):
        def at(x):
            return tensor([x if i==j else np.eye(2) for j in range(3)])
        P=k(at(np.ones((2,2))*.5),np.eye(d))
        B=k(at(np.diag([1.,0.])),expm(-1j*tau*g))+k(at(np.diag([0.,1.])),expm(-1j*tau*g/3))
        H+=P+B@P@adj(B)
    return herm(H)
def weight(L):return 160*3*((L+1)**2+3)
def vectors(Q,U,L):
    # Compare any front to completed powers by changing at most 3*2 gates.
    V=U[2]@U[1]@U[0]
    powers={-2:adj(V)@adj(V),-1:adj(V),0:np.eye(len(V))}
    for i in range(1,L+1):powers[i]=V@powers[i-1]
    out=[]
    for z in Q:
        q=heights(z)
        W=powers[min(q)]
        for j in range(min(q),max(q)):
            for i,t in enumerate(q):
                if t>j:W=U[i]@W
        out.append(W)
    return out
def trial(L,h):
    _,Q,_,edges=clock(3,L)
    H=gates(h);U=[expm(-1j*g/L) for g in H]
    W=vectors(Q,U,L)
    mismatch=max(norm(W[j]-U[i]@W[r],2) for r,j,i in edges)
    bound=3*max(sum(norm(m@n-n@m,2) for n in H) for m in H)/L**2
    assert mismatch<bound+1.e-10
    x=np.exp(1j*np.arange(len(h[0]))**2/13)
    x/=norm(x)
    f=np.array([w@x for w in W])
    move=.5*weight(L)*sum(norm(f[j]-U[i]@f[r])**2 for r,j,i in edges)/len(Q)
    assert move<=1.5*weight(L)*mismatch**2+1.e-9
    cost=sum(norm(f@(.5*(expm(1j*.8*A)-expm(1j*.8*A/3))).T)**2 for A in h)/len(Q)
    v=expm(-.5j*sum(H))@x
    err=max(norm(u-v) for u,z in zip(f,Q) if z[0]==L//2)
    return [L,float(mismatch),float(bound),float(move),float(cost),float(err)]
def combined(L):
    x=np.array([[0.,1.],[1.,0.]])
    z=np.diag([1.,-1.]);I=np.eye(2)
    h=[.13*z+.03*I,.11*x+.04*I,.065*(x-z)-.023*I]
    g=gates(h)
    assert norm(g[0]@g[2]-g[2]@g[0])>1.e-4
    U=[k(np.eye(8),expm(-1j*a/L)) for a in g]
    _,Q,_,edges=clock(3,L)
    D=16;n=len(Q);ident=np.eye(D)
    check=checks(h)
    Z=k(np.eye(n),check)
    for i,j,k0 in edges:
        a=slice(i*D,(i+1)*D);b=slice(j*D,(j+1)*D)
        Z[a,a]+=.5*weight(L)*ident;Z[b,b]+=.5*weight(L)*ident
        Z[b,a]-=.5*weight(L)*U[k0];Z[a,b]-=.5*weight(L)*adj(U[k0])
    vals,X=eigh(Z,subset_by_index=(0,3))
    res=float(norm(Z@X-X*vals,2))
    assert res/max(1.,weight(L))<1.e-10 and 0<vals[0]<1
    v=X[:,0].reshape(n,D)
    W=vectors(Q,U,L)
    back=np.array([adj(w)@t for w,t in zip(W,v)])
    init=back.mean(axis=0);init/=norm(init)
    p=0.;delta=0.;trajectory=0.
    for s in range(L+1):
        ind=[j for j,q in enumerate(Q) if q[0]==s]
        f=v[ind];q0=norm(f)**2
        p=max(p,abs(q0*(L+1)-1.))
        expected=np.array([W[j]@init for j in ind])/math.sqrt(9)
        delta=max(delta,norm(f/math.sqrt(q0)-expected))
        exact=k(np.eye(8),expm(-1j*s*sum(g)/L))@init
        trajectory=max(trajectory,norm(f/math.sqrt(q0)-exact[None,:]/3))
    E0=float(sum(np.vdot(w,check@w).real for w in v))
    EP=float(.5*weight(L)*sum(norm(v[j]-U[m]@v[i])**2 for i,j,m in edges))
    assert abs(E0+EP-vals[0])<1.e-8
    return [L,len(Z),float(vals[0]),E0,EP,res,float(p),float(delta),float(trajectory)]
def main():
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('LOCALCLOCK',os.getpid(),flush=True)
    m=[]
    for n in (2,4,8,12):
        v=combined(n);m.append(v)
        print('FULL',n,v[2],v[-1],flush=True)
    C=chain()
    h=[C.sectors(j)[0] for j in range(3)]
    r=[trial(n,h) for n in (4,8,16,32,64,128)]
    assert r[-1][3]<r[0][3]/50 and r[-1][-1]<r[0][-1]/10
    save('localclock',dict(joint=m,trial=r,
         full_fields=['L','dim','energy','check','move','residual','relative_probability','conditional','ideal_trajectory'],
         trial_fields=['L','mismatch','upper','move','check','max_error']),('transport.py','quantum_core.py'))
if __name__=='__main__':
    if Path('localclock.json').exists():raise FileExistsError('Use fresh folder')
    main()
