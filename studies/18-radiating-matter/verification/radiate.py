"""Perturbation about four freely propagating modes. No input tensor waveform."""
from fd import *
from scipy.integrate import solve_ivp
g=np.diag([-1.,1.,1.,1.])
r=np.array([[-3,-2,0,-2],[-3,2,0,2],[2,1,1,-1],[2,-1,-1,-1]],float)
q=-r.sum(0)
E=np.array([[[1,0,0],[0,-1,0],[0,0,0]],[[0,1,0],[1,0,0],[0,0,0]]])/math.sqrt(2.)
def dot(u,v):return u@g@v
def cross(u,v):return np.outer(u,v)+np.outer(v,u)
def prop(R,b):
    S=R+b
    v=cross(R,S)-g*(dot(R,S)+1.)
    return v/(dot(S,S)+1.)
def tensor(weights=(1,1,1,1),contact=1.):
    return -sum(a*prop(x,q) for a,x in zip(weights,r))-contact*g
def TT(S):return (E*S[-3:,-3:]).sum((1,2))
def transient(t,y):
    # Independent divergence of the full order-lambda scalar stress.
    F=np.exp(-1j*r[:,0]*t);Y=y[:4];V=y[4:8]
    dF=-1j*r[:,0]*F
    cubic=-np.prod(F)/F
    A=cubic-(1+(third[:,1:]**2).sum(1))*Y
    def grad(z,d,p):return np.concatenate([(-d)[:,None],1j*p*z[:,None]],axis=1)
    P=grad(F,dF,r[:,1:]);dP=grad(dF,-r[:,0]**2*F,r[:,1:])
    G=grad(Y,V,third[:,1:]);dG=grad(V,A,third[:,1:])
    S=-g.astype(complex)*np.prod(F);dS=1j*q[0]*S
    for i in range(4):
        S+=cross(P[i],G[i])-g*(dot(P[i],G[i])+F[i]*Y[i])
        dS+=cross(dP[i],G[i])+cross(P[i],dG[i])-g*(
          dot(dP[i],G[i])+dot(P[i],dG[i])+dF[i]*Y[i]+F[i]*V[i])
    return peak(dS[0]-1j*q[1:]@S[1:]),TT(S)
third=r.sum(0)-r
K=1+(third[:,1:]**2).sum(1)
w=np.sqrt(K);sigma=third[:,0]
leg=-(np.einsum('aij,bi,bj->ab',E,r[:,1:],third[:,1:])*2)
def rhs(t,y):
    if time.perf_counter()-t0>210:raise TimeoutError()
    F=np.exp(-1j*t*r[:,0])
    source=leg@(F*y[:4])
    return np.r_[y[4:8],-K*y[:4]-F.prod()/F,y[10:12],-q[0]**2*y[8:10]+2*source]
def average(t):
    avg=lambda x:np.expm1(1j*x*t)/(1j*x*t)
    D=K-sigma**2
    return leg@((-1+.5*(1+sigma/w)*avg(sigma-w)+.5*(1-sigma/w)*avg(sigma+w))/D)
def solve(tol):
    times=np.array([1.,4.,16.,32.,64.,128.,256.,512.])
    y=solve_ivp(rhs,(0.,times[-1]),np.zeros(12,complex),method='DOP853',
                t_eval=times,rtol=tol,atol=.01*tol)
    assert y.success
    rows=[]
    for t,z in zip(times,y.y.T):
        avg=np.exp(-1j*q[0]*t)*(z[10:12]+1j*q[0]*z[8:10])/(2*t)
        div,S=transient(t,z)
        short=leg@(np.exp(-1j*r[:,0]*t)*z[:4])
        assert max(div,peak(short-S))<1.e-9
        err=peak(avg-average(t))
        rows.append([float(t),avg.real.tolist(),avg.imag.tolist(),err,
                     peak(avg-TT(tensor())),div,peak(short-S)])
    assert max(x[3] for x in rows)<1.e-5
    print('TIME',tol,y.nfev,rows[-1][1],rows[-1][3],flush=True)
    return dict(tol=tol,nfev=y.nfev,rows=rows)
if __name__=='__main__':
    if Path('radiate.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('RADIATE',os.getpid(),flush=True)
    assert all(dot(v,v)==-1. for v in r) and dot(q,q)==0.
    M=tensor();W=q@g@M
    assert peak(W)<1.e-14 and peak(TT(M)-np.array([-12/5,2/3])/math.sqrt(2))<1.e-13
    runs=[solve(t) for t in (1.e-8,2.e-11)]
    save('radiate',dict(external=r.tolist(),wave=q.tolist(),denominators=(K-sigma**2).tolist(),
      source=M.tolist(),polarization=TT(M).tolist(),ward=W.tolist(),runs=runs,
      no_contact=(q@g@tensor(contact=0.)).tolist(),
      unequal=(q@g@tensor((1,1.2,1,1.2))).tolist(),
      columns=['time','real','imag','finite_time_identity_error','resonant_error',
               'instantaneous_divergence','tt_readout_error']))
