"""Recover a boundary generator from equilibrium and two scalar port readings.
No proportionality constraints are inserted in the inverse solve.
"""
from paths_core import *
from scipy.linalg import eigh,svd,expm,null_space,svdvals

def basis(data):
    st,E,A,d=data
    n=len(st)
    X=np.zeros((n+len(E),n,n))
    for i in range(n): X[i,i,i]=1
    for i,(a,b,_,_) in enumerate(E):
        X[n+i,a,b]=X[n+i,b,a]=1/math.sqrt(2)
    return X
def lossmap(H,X):
    return (H@X-X@H).reshape(len(X),-1).T
def diag_eval(M):
    x,V=eigh(M);return x,V
def metrics(H,Q,rho,L,psi,B):
    U=expm(-1j*.8*Q)
    E,V=eigh(H)
    R=V.T@Q@V
    h2=float(np.trace(H@comm(Q,comm(rho,Q))).real)
    return dict(kick_work=float(np.trace(H@(U@rho@U.conj().T-rho)).real),
        work_curvature=h2,thermal_stationarity=float(np.linalg.norm(comm(rho,Q))),
        comm=float(np.linalg.norm(comm(H,Q))),fit=projective_fit(H,Q),
        phase_error=float(np.linalg.norm(U-expm(-1j*.8*L*H),2)),
        psi_action_error=float(np.linalg.norm(Q@psi-L*B@psi)))
def main():
    data=legal(2,1);st,E,A,d=data
    H,psi,B=matrices(data)
    n=len(st);X=basis(data)
    M=lossmap(H,X)
    mu=psi@B@psi; v=B@psi-mu*psi
    var=float(v@v)
    C=np.vstack([psi@(X@psi).T,v@(X@psi).T])
    assert C.shape==(2,len(X))
    # Calibrations are the mean and signed covariance of independent branch choices.
    x,V=eigh(H); w=np.exp(-.8*(x-x[0]));rho=V@np.diag(w/w.sum())@V.T
    U=null_space(C)
    J=M@U
    _,s,Y=svd(J,full_matrices=False)
    out=[]
    for t in (0.,.01,.1,.3,.5,.8):
        read=(1-t)/(1+t)
        y=np.array([read*mu,read*var])
        z=np.linalg.lstsq(np.vstack((M,C)),np.r_[np.zeros(len(M)),y],rcond=None)[0]
        Q=np.tensordot(z,X,axes=1)
        fit=projective_fit(H,Q)
        err=float(np.max(abs(np.linalg.eigvalsh(Q)-read*x)))
        assert abs(fit[0]-read)<1.e-10 and abs(fit[1])+fit[2]+err<1.e-9
        out.append([t,read,*fit,err])
    t=.3;scale=(1-t)/(1+t)
    Q=np.tensordot(np.linalg.lstsq(np.vstack((M,C)),np.r_[np.zeros(len(M)),scale*mu,scale*var],rcond=None)[0],X,axes=1)
    naive=H+(scale-1)*B
    # Swap two equivalent exit edges of the first slot. The odd subspace is dark.
    D=np.zeros_like(H)
    ind={s:i for i,s in enumerate(st)}
    for a,state in enumerate(st):
        if state[0]==(1,1):
            b=ind[((1,2),state[1])]
            D[a,a]=D[b,b]=.5;D[a,b]=D[b,a]=-.5
    assert np.linalg.norm(comm(H,D))+np.linalg.norm(D@psi)<1.e-12
    assert not np.all(bandmask(H,1)[D!=0]) and np.all(bandmask(H,2)[D!=0])
    # Make the two previously equivalent directions distinguishable.
    e=np.zeros(n);e[0]=1.;e[ind[((1,1),(0,0))]]=-math.sqrt(6/5)
    e/=np.linalg.norm(e); R=np.outer(e,e)
    assert abs(e@psi)<1e-12
    split=float(np.linalg.norm(comm(H+.17*R,D)))
    cases={k:metrics(H,q,rho,scale,psi,B) for k,q in
        [('reconstructed',Q),('boundary_only',naive),('dark',Q+.17*D)]}
    assert cases['boundary_only']['kick_work']>1e-5 and cases['dark']['phase_error']>.1
    assert abs(cases['reconstructed']['kick_work'])<1e-12 and split>.05
    # The dephasing flow with linear port values held fixed. Algorithmic parameter only.
    init=np.tensordot(X,naive,axes=([1,2],[0,1]))
    goal=np.tensordot(X,Q,axes=([1,2],[0,1]))
    assert np.linalg.norm(C@(init-goal))<1e-10
    coef=Y@(U.T@(init-goal))
    decay=[]
    for a in (0.,.1,1.,10.,100.,1000.,5000.,20000.,1/s[-1]**2,5/s[-1]**2,25/s[-1]**2):
        dx=U@(Y.T@(np.exp(-s*s*a)*coef))
        decay.append([a,float(np.linalg.norm(dx)),float(np.linalg.norm(M@dx))])
    assert decay[-1][1]<1.e-8
    scan=[]
    for g in (1.,.3,.1,.03,.01,.003,.001,.0001):
        h,_,_=matrices(data,contact=g); mm=lossmap(h,X)
        ss=svdvals(mm)
        assert abs(ss[-2])<1.e-10 and ss[-3]>1.e-10
        # fixed normalized error orthogonal to I,H with smallest available current
        scan.append([g,float(ss[-3]),float(svdvals(mm@U)[-1])])
    save("recovery",dict(port=[float(mu),var],columns=["t","N","recovered","offset","nonaffine","max_eig_residual"],
        recovered=out,cases=cases,split_dark_comm=split,
        slowest=float(s[-1]),decay=decay,link_columns=["strength","unanchored_sigma","anchored_sigma"],linkscan=scan))
if __name__=="__main__":main()
