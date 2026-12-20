"""One shear, one oscillator, a shared exchange doublet and an open record.
Full edge sector is reduced with an explicit intertwiner, not by omitting its energy test.
"""
from ringbits import *
from scipy.linalg import block_diag,expm,eigh
def dag(z):return z.conj().T
def kron(*z):
    k=np.ones((1,1))
    for w in z:k=np.kron(k,w)
    return k
def rate(t):
    R=np.array([[0.,1.],[-1.,0.]])
    Z=np.diag([1.,-1.]);X=np.array([[0.,1.],[1.,0.]])
    Y=t*Z+math.sqrt(1-t*t)*X
    F=Z@R;B=R.T@Y
    C=kron(F,B)+kron(B,F)
    return -.25*(C+dag(C))
def physical(n,U):
    hbar=.25
    s=(np.diag(n)-1)/4
    vol=np.sqrt(1-s*s)
    P=(dag(U)-U)/(2j)
    # Only Pi_12=2*pi^12 is dynamical. The full classical quadratic form reduces to Pi_12^2/v.
    K=kron(P@np.diag(1/vol)@P,np.eye(3))
    b=np.diag(np.sqrt(np.arange(1.,3.)),1)
    x=math.sqrt(hbar/2)*(b+dag(b));p=-1j*math.sqrt(hbar/2)*(b-dag(b))
    potential=kron(np.diag(vol/(1+s)),x@x)/2
    H=K+.5*kron(np.diag(1/vol),p@p)+potential
    return H,potential
def solve():
    P,n,U0,V,_=build(2,True)
    X=kron(U0,np.eye(3))
    big,_=physical(n,V)
    g,v=physical(np.diag(np.arange(3)),np.roll(np.eye(3),1,axis=0))
    maperr=max(peak(kron(P,np.eye(3))@X),peak(big@X-X@g))
    S=np.eye(4)[:,[0,2,1,3]];sym=.5*(S+np.eye(4))
    anti=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    A=rate(1.);B=rate(1/3)
    fast=max(peak(A@anti-anti),peak(B@anti-anti/3))
    G=kron(A,g);J=kron(B,g)
    I=np.eye(len(g));Y=kron(anti[:,None],I)
    bypass=J+kron(np.eye(4)-B,v)
    wrong=peak(dag(Y)@(bypass-G/3)@Y)
    assert max(maperr,fast,peak(dag(Y)@(J-G/3)@Y))<1e-11 and wrong>.01
    times=5;dt=.13;hbar=.25;scale=12.;tau=.45
    C1=expm(-1j*tau*G);C2=expm(-1j*tau*J)
    L=block_diag(C1,C1,C2,C2)
    term=kron(sym,np.eye(len(G)))
    H0=term+dag(L)@term@L+4*kron(np.eye(4),sym,I)
    step=kron(np.eye(4),expm(-1j*dt*G/hbar))
    R=np.eye(times,k=-1);diag=R@R.T+R.T@R
    H=kron(np.eye(times),H0)+scale/2*(kron(diag,np.eye(len(H0)))-kron(R,step)-kron(R.T,dag(step)))
    vals,vectors=eigh(H)
    w,Q=eigh(g)
    expected=1-np.cos(tau*w/3)
    assert w[0]>0 and vals[9]>1 and expected[-1]<.1
    gaperr=peak(vals[:9]-expected)
    hist=[]
    for j,a in enumerate(w):
        control=np.array([0.,1.,-np.exp(-1j*tau*a/3),0.])/math.sqrt(2)
        trajectory=np.exp(-1j*np.arange(times)*dt*a/hbar)/math.sqrt(times)
        hist.append(np.kron(trajectory,np.kron(control,np.kron(anti,Q[:,j]))))
    M=np.column_stack(hist)
    err=max(gaperr,peak(H@M-M*expected),peak(dag(M)@M-np.eye(9)))
    # Start from a basis excitation only at record zero, then use the actual low spectrum.
    input0=np.kron(np.eye(times)[0],np.kron(anti,np.kron(anti,np.eye(9)[0])))
    vec=vectors[:,:9]@(dag(vectors[:,:9])@input0);vec/=np.linalg.norm(vec)
    Z=vec.reshape(times,-1)
    rates=np.linalg.norm(Z,axis=1)**2
    moving=peak(Z[1:]-Z[:-1]@step.T)
    err=max(err,peak(rates-1/times),moving)
    obs=[]
    for trial in Z:
        prob=np.sum(abs(trial.reshape(4,4,3,3))**2,axis=(0,1))*times
        obs.append([float(prob.sum(1)@np.array([-.25,0,.25])),float(prob.sum(0)@np.arange(3.))])
    assert err<1.e-10 and max(z[0] for z in obs)-min(z[0] for z in obs)>.01
    return dict(full_dimension=256*3*4*4*times,computed_dimension=len(H),embedding=maperr,
       fast=fast,bypass=wrong,angular_energies=w.tolist(),band=vals[:10].tolist(),
       theory=expected.tolist(),spectral_error=gaperr,move_error=moving,
       rates=rates.tolist(),trajectory=obs,max_error=err)
if __name__=='__main__':
    if Path('stringcell.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('STRINGCELL',os.getpid(),flush=True)
    ans=solve()
    print('CHECK',ans['max_error'],ans['trajectory'][0],ans['trajectory'][-1],flush=True)
    save('stringcell',ans,('ringbits.py',))
