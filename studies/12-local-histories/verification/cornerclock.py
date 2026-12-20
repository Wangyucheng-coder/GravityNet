"""Finite quantum lift of the replacement corner sampler with local records.
Three spatial sites, three active diagonal metric components and three levels each.
The momentum matrix is a diagnostic hard cutoff, not the continuous-torus limit.
"""
from corner import *
from localclock import clock,weight,checks,gates,vectors
from quantum_core import norm,herm,adj,expm,eigh,k,tensor,skew as generator
import gc
def matrix(u):
    return sum(k(generator(i),u[i]) for i in range(3))
def turn(B):
    E=np.eye(len(B))
    return np.linalg.solve(E-.5*B,E+.5*B)
def loops(U,V,c):
    # Assemble each oriented rotation, never use a commuting cross-product identity.
    H=0.;i,j=(c+1)%3,(c+2)%3
    for a,b0 in itertools.product((-1,1),repeat=2):
        P=U if a==1 else adj(U);Q=V if b0==1 else adj(V)
        W=(P@Q@adj(P)@adj(Q)).reshape(3,27,3,27)
        H=H+(a*b0/8)*(W[j,:,i,:]-W[i,:,j,:])
    return H
def models():
    cfg=np.array(list(itertools.product((-1,0,1),repeat=3)))
    g0=np.array([[1.23,1.01,1.31],[1.06,1.27,1.04],[1.14,1.09,1.17]])
    delta=np.array([.19,.16,.21])
    diag=np.broadcast_to(g0[:,None,:],(3,27,3)).copy()
    for j in range(3):diag[j,:,j]+=delta[j]*cfg[:,j]
    f=t.tensor(diag)[:,None,None,:,:]
    g=t.diag_embed(f)
    Ga,F=bundle(g,1.)
    Gam=corners(Ga,7)[:,:,0,0].numpy()
    Curv=corners(F,0)[:,:,0,0].numpy()
    e=np.sqrt(diag)
    v=e.prod(-1)
    zero=density(g,0*g,f[...,0]*0,f[...,0]*0,1.)[:,0,0].numpy()
    unit=0.;test=0.;linear=[];off=0.
    for x in range(3):
        # hbar_cell=0.045, in the real three-position chart.
        P=-1j*.045*(np.eye(3,k=1)-np.eye(3,k=-1))/(2*delta[x])
        P=tensor([P if i==x else np.eye(3) for i in range(3)])
        K=[]
        for i in range(3):
            m=(2*int(i==x)-1)*diag[x,:,x]*e[x,:,i]/v[x]
            K.append([herm(m[:,None]*P) if i==j else 0.*P for j in range(3)])
        H=[]
        # In this strip each of the two longitudinal corners occurs four times.
        assert max(abs(Gam[0,x]-Gam[2,x]).ravel())<1e-12
        for alpha in (0.,1.):
            dens=0.
            for seed in (0,1):
                U={}
                for i in range(3):
                    for s in (-1,1):
                        A=matrix([np.diag(Gam[seed,x,:,i,j])+alpha*s*K[i][j] for j in range(3)])
                        q=turn(A)
                        unit=max(unit,norm(adj(q)@q-np.eye(len(q))))
                        U[i,s]=q
                for r in range(3):
                    i,j=(r+1)%3,(r+2)%3
                    a=loops(U[i,1],U[j,-1],r);z=loops(U[i,-1],U[j,1],r)
                    R=.5*(a+z)+np.diag(Curv[seed,x,:,r,r])
                    dens=dens+.5*herm(e[x,:,r,None]*R)
            H.append(dens)
        test=max(test,norm(H[0]-np.diag(zero[x])))
        linear.append(H[1])
    assert max(test,unit)<1.e-10
    parity=(cfg!=0)@np.array([1,2,4])
    groups=[np.flatnonzero(parity==k0) for k0 in range(8)]
    off=max(norm(q*(parity[:,None]!=parity[None,:])) for q in linear)
    assert off<1.e-11
    comm=[float(norm(a@z-z@a,2)) for a,z in itertools.combinations(linear,2)]
    assert max(comm)>1.e-7
    return linear,groups,[float(unit),float(test),float(off)],comm
def one(L,h):
    _,Q,_,edges=clock(3,L)
    D=8*len(h[0]);n=len(Q)
    J=weight(L)
    B=checks(h)
    A=gates(h)
    U=[k(np.eye(8),expm(-1j*g/L)) for g in A]
    eye=np.eye(D)
    Z=k(np.eye(n),B)
    for i,j,r in edges:
        l=slice(i*D,(i+1)*D);m=slice(j*D,(j+1)*D)
        Z[l,l]+=.5*J*eye;Z[m,m]+=.5*J*eye
        Z[m,l]-=.5*J*U[r];Z[l,m]-=.5*J*adj(U[r])
    ev,sol=eigh(Z,subset_by_index=[0,1])
    res=float(norm(Z@sol-sol*ev))
    assert res<1.e-7
    X=sol[:,0].reshape(n,D)
    cost=float(np.vdot(X,X@B.T).real)
    move=float(.5*J*sum(norm(X[j]-U[r]@X[i])**2 for i,j,r in edges))
    assert abs(move+cost-ev[0])<1.e-7
    W=vectors(Q,U,L)
    root=sum(adj(w)@v for w,v in zip(W,X))
    root/=norm(root)
    diff=0.;prob=0.
    for s in range(L+1):
        g=X[s*9:(s+1)*9]
        prob=max(prob,abs(norm(g)**2*(L+1)-1))
        exact=k(np.eye(8),expm(-1j*sum(A)*s/L))@root
        diff=max(diff,norm(g/norm(g)-exact[None,:]/3.))
    return [len(Z),float(ev[0]),float(ev[1]),cost,move,res,float(diff),float(prob)]
def run():
    h,blocks,check,comm=models()
    print('CHECK',check,comm,flush=True)
    rows=[]
    for L in (2,4):
        row=[]
        for j,I0 in enumerate(blocks):
            if psutil.virtual_memory().available<4*2**30:raise MemoryError()
            vals=one(L,[q[np.ix_(I0,I0)] for q in h])
            row.append([j,*vals])
            gc.collect()
        idx=min(range(8),key=lambda k:row[k][2])
        print('SPECTRUM',L,idx,row[idx][2],row[7][2],flush=True)
        rows.append(dict(L=L,lowest=idx,blocks=row))
    return dict(chart_step=.045,checks=check,operator_comm=comm,rows=rows,
        labels=['mask','dim','first','second','check','propagation','residual','history','readout_error'],
        torch=str(t.__version__))
if __name__=='__main__':
    if Path('cornerclock.json').exists():raise FileExistsError('Fresh folder')
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    print('CORNERCLK',os.getpid(),flush=True)
    save('cornerclock',run(),('transport.py','localclock.py','quantum_core.py','corner.py','link_core.py'))
