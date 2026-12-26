"""All constant SPD backgrounds: Fourier-symbol tests of the local completion."""
import itertools
from adm_flow import record, np
from staggered import staggered_symbols

pairs = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
lift = np.zeros((6,3,3))
for s,(i,j) in enumerate(pairs):
    lift[s,i,j]=lift[s,j,i]=1.
dual = lift/np.array([1.,1.,1.,2.,2.,2.])[:,None,None]
I = np.eye(3)
Z = np.zeros((6,6))
Id = np.eye(6)
symp = np.block([[Z, Id],[-Id, Z]])


def norm(a):
    return float(np.linalg.norm(a, ord=2))


def dagger(a):
    return a.conj().T


def flat(k):
    l = k @ k
    kk = np.outer(k,k)
    u = lift @ k
    a = u[:,:,None]*k
    t = np.trace(lift,axis1=1,axis2=2)
    curv = l*t-u @ k
    ric = .5*(l*lift+t[:,None,None]*kk-a-a.transpose(0,2,1))
    vgrad = ric-3*curv[:,None,None]*I-2.5*t[:,None,None]*(l*I-kk)
    kinetic = 2*dual-np.trace(dual,axis1=1,axis2=2)[:,None,None]*I
    va = np.einsum('aij,bij->ab',lift,vgrad)
    ma = np.einsum('aij,bij->ab',dual,kinetic)
    return va,ma,-curv,-2j*(dual @ k).T


def frame(e):
    inv=np.linalg.inv(e)
    q=np.einsum('aij,bij->ab',dual,inv.T @ lift @ inv)
    mu=np.linalg.det(e)
    p=np.einsum('aij,bij->ab',lift,e @ dual @ e.T)/mu
    return q,p,inv.T,mu


def construct(e, info, theta, delta, b, native=True):
    q,p,co,mu=info
    phase=np.exp(.5j*theta)
    if native:
        tq=np.eye(6,dtype=complex)
        tp=tq.copy()
        for axis,(i,j) in enumerate(((3,4),(3,5),(4,5))):
            u=1-b[axis]**2
            y=b[axis]/phase[axis]
            z=-u/phase[axis]**2
            tq[[i,j]]=np.array([[y,z],[u,y*(1+u)]]) @ tq[[i,j]]
            tp[[i,j]]=np.array([[y*(1+u),z],[u,y]]) @ tp[[i,j]]
        sh=np.r_[np.ones(3),phase[0]*phase[1],phase[0]*phase[2],phase[1]*phase[2]]
        q=(dagger(tp) @ q)/sh[:,None]
        p=(dagger(tq) @ p)/sh[:,None]
        u=np.diag(np.diag(co))
        k=(u+(co-u)*np.outer(b,b)) @ delta
        el=np.diag(np.diag(e))
        drag=(el+(e-el)*np.outer(b,b)).T
    else:
        k=co @ (b*delta)
        drag=np.diag(b) @ e.T
    va,ma,c,d=flat(k)
    kv=mu**6*(dagger(q) @ va @ q)
    km=mu**6*(dagger(p) @ ma @ p)
    row=np.zeros((4,12),complex)
    row[0,:6]=mu**6*(c @ q)
    row[1:,6:]=mu*phase[:,None]*(drag @ d @ p)
    return kv,km,row,k,norm(dagger(q) @ p-Id/mu)


def test_case(e,n=8,r=2):
    theta,d,v=staggered_symbols(n,r)
    info=frame(e)
    mu=info[-1]
    qerr,herm,linear,first,vanish,parity,cov,rank=0.,0.,0.,0.,0.,0.,0.,4
    ratio=10.
    below=0.
    for idx in itertools.product(range(n),repeat=3):
        if not any(idx):
            continue
        i=np.array(idx)
        b=v[i]*(3-v[i]**2)/2
        kv,km,c,k,err=construct(e,info,theta[i],d[i],b)
        qerr=max(qerr,err)
        herm=max(herm,norm(kv-dagger(kv)),norm(km-dagger(km)))
        rank=min(rank,int(np.linalg.matrix_rank(c)))
        # Project the complete constraint time derivative onto the nullspace.
        p0=np.eye(12)-np.linalg.pinv(c) @ c
        evol=np.block([[Z,km],[-kv,Z]])
        linear=max(linear,norm(c @ evol @ p0)/max(1.,norm(c)*norm(evol)))
        first=max(first,norm(c @ symp @ dagger(c))/max(1.,norm(c)**2))
        # Compare the two physical oscillators after reducing by the gauge orbit.
        gauge=symp @ dagger(c)
        _,_,right=np.linalg.svd(np.vstack((c,dagger(gauge))))
        orth=dagger(right[-4:])
        phys=dagger(orth) @ evol @ orth
        target=mu**10*(k @ k)
        cov=max(cov,norm(phys @ phys+target*np.eye(4))/target)
        ratio=min(ratio,float(np.linalg.norm(k)/np.linalg.norm(theta[i]*n/(2*np.pi))))
        if max(np.minimum(i,n-i))<=r:
            v0,m0,c0,_,_=construct(e,info,theta[i],d[i],b,False)
            below=max(below,norm(c-c0),norm(kv-v0),norm(km-m0))
        if idx in ((1,2,3),(4,3,1),(4,4,4)):
            for bits in itertools.product((-1.,1.),repeat=3):
                j=np.array(bits)
                a=construct(e,info,theta[i],d[i],j)
                t=construct(e,info,theta[i],d[i],j,False)
                vanish=max(vanish,*(norm(x-y) for x,y in zip(a[:3],t[:3])))
            for axis in range(3):
                ti=theta[i].copy()
                ti[axis]+=2*np.pi
                di,bj=d[i].copy(),b.copy()
                di[axis]*=-1
                bj[axis]*=-1
                a=construct(e,info,ti,di,bj)
                parity=max(parity,*(norm(x-y) for x,y in zip(a[:3],(kv,km,c))))
    assert rank==4 and ratio>0
    assert max(linear,first,cov,qerr)<2e-9
    assert max(parity,vanish,herm,below)<2e-7
    return dict(frame=e.tolist(),grid=n,radius=r,checked_nonzero_modes=n**3-1,
                min_constraint_rank=rank,min_frequency_ratio_before_lapse=ratio,
                symplectic_error=qerr,hermiticity=herm,first_class_relative=first,
                relative_constraint_propagation=linear,physical_square_error=cov,
                transfer_low_defect=below,formal_sign_defect=vanish,storage_periodicity=parity)


def test():
    frames=[I,np.array([[1.,1.,1.],[0.,1.,1.],[0.,0.,1.]]),
            np.array([[.9,-.35,.45],[0.,1.4,-.63],[0.,0.,.8]]),
            np.array([[1.2,.56,-.28],[0.,.85,.07],[0.,0.,1.25]])]
    return dict(cases=[test_case(e) for e in frames])


if __name__ == '__main__':
    record("local_frames",test,('staggered.py',))
