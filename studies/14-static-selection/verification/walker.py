"""True finite local echo ring and two-copy checks. The measured space is the
legal domain-wall sector, and the actual gates are Q and +/-P in that order.
"""
from fd import *
from scipy.linalg import eigh,norm
import itertools
def setup(d,nu):
    eta=2*np.pi/d
    q=(np.arange(d)-d//2)*eta;p=2*np.pi*np.fft.fftfreq(d)
    Q=np.sin(q);P=nu*np.sin(p)+1-np.cos(p)
    w=math.sqrt(eta*nu) if nu else eta**(2/3)
    f=np.exp(-.5*(q/w)**2);f/=norm(f)
    return eta,q,Q,P,f,w
def op(x,g,m):
    return g*x if m==0 else np.fft.ifft(g*np.fft.fft(x,axis=0),axis=0)
def legal(m,b):
    # L=0, R=1, marker states=2 through 2*b+1.
    def ok(a,c):return (a==0 and c!=1) or (c==1 and a!=0)
    good=[]
    for z in itertools.product(range(2+2*b),repeat=m):
        if z[0]!=1 and z[-1]!=0 and all(ok(i,j) for i,j in zip(z,z[1:])):
            good.append(z)
    assert len(good)==2*b*m
    for z in good:
        i=next(k for k,t in enumerate(z) if t>1)
        q=list(z)
        if q[i]<2+b:
            if i<m-1:q[i:i+2]=[0,q[i]]
            else:q[i]+=b
        else:
            if i>0:q[i-1:i+1]=[q[i],1]
            else:q[0]-=b
        assert tuple(q) in good
    return len(good)
def single(d,nu):
    eta,q,Q,P,f,w=setup(d,nu)
    tau=eta
    U=np.diag(np.exp(-1j*tau*Q))
    R=np.fft.ifft(np.exp(-1j*tau*P)[:,None]*np.fft.fft(np.eye(d),axis=0),axis=0)
    # Each label has four positions. Both have the same first gate.
    a=np.eye(d,dtype=complex)
    H=np.zeros((8*d,8*d),complex)
    def s(k,j):return slice((4*k+j)*d,(4*k+j+1)*d)
    for k,v in enumerate([R,R.conj().T]):
        for j,gate in enumerate((U,v,a,a)):
            left=s(k,j);right=s(k,(j+1)%4)
            H[left,left]+=16*a;H[right,right]+=16*a
            H[right,left]-=16*gate;H[left,right]-=16*gate.conj().T
    for i,j in itertools.product((0,1),repeat=2):
        H[s(i,0),s(j,0)]+=4*((-1)**(i+j))*a
    # Diagonalize before constructing a root trial state.
    scale=eta*tau*tau
    e,basis=eigh(H,subset_by_index=[0,2])
    residual=norm(H@basis-basis*e)
    assert residual<1e-9 and e[0]>-1.e-10
    # Independent effective penalty, no path indices.
    Z=np.fft.ifft(P[:,None]*np.fft.fft(a,axis=0),axis=0)
    E=np.diag(Q*Q)+Z@Z
    best=eigh(E,eigvals_only=True,subset_by_index=(0,0))[0]/eta
    # Parallel-transport a linear interpolation, exactly periodic around each loop.
    path=np.zeros((8*d,),complex)
    total=0.
    for k,v in enumerate((R,R.conj().T)):
        W=v@U
        delta=(W.conj().T@f-f)
        total+=.5*norm(delta)**2
        for j,g in enumerate((a,U,W,W)):
            path[s(k,j)]=g@(f+(j/4)*delta)/math.sqrt(8)
    form=np.vdot(path,H@path).real
    assert abs(form-total)<1.e-10
    bound=total/(scale*norm(path)**2)
    assert e[0]/scale<=bound+1e-7
    return [d,float(e[0]/scale),float(best),float(bound),float(residual)]
def twin(d,nu,chirp):
    eta,q,Q,P,f,w=setup(d,nu)
    x=np.outer(f,f)*np.exp(1j*chirp*np.outer(q/w,q/w))
    def apply(y,g,m):
        return op(y,g[:,None],m)-op(y.T,g[:,None],m).T
    def kick(y,g,m):
        left=op(y,np.exp(-1j*eta*g[:,None]),m)
        return op(left.T,np.exp(1j*eta*g[:,None]),m).T
    u=apply(x,Q,0);v=apply(x,P,1)
    cost=(norm(u)**2+norm(v)**2)/(2*eta)
    lower=abs(np.vdot(u,v).imag)/eta
    assert cost+1.e-10>=lower
    costring=sum(norm(kick(kick(x,Q,0),sg*P,1)-x)**2 for sg in (-1,1))/(4*eta**3)
    epr=np.eye(d)/math.sqrt(d)
    # In matrix notation right copy with transpose acts by right multiplication by P.
    pm=np.fft.ifft(P[:,None]*np.fft.fft(np.eye(d),axis=0),axis=0)
    fake=norm(pm@epr-epr@pm)
    actual=norm(pm@epr-epr@pm.T)
    assert fake<1.e-12
    return [d,chirp,float(cost),float(lower),float(costring),float(actual),float(fake)]
if __name__=='__main__':
    if Path('walker.json').exists():raise FileExistsError("new folder required")
    if psutil.virtual_memory().available<2*2**30:raise MemoryError()
    print('WALKER',os.getpid(),flush=True)
    tests=[legal(m,2) for m in (2,3,4,5)]
    out=[]
    for nu in (0.,.8):
        runs=[single(d,nu) for d in (16,32,64,128,256)]
        duo=[twin(d,nu,q) for d,q in itertools.product((64,256,512),(0.,.5))]
        print('RING',nu,runs[-1],duo[-1],flush=True)
        out.append(dict(nu=nu,single=runs,two=duo))
    save('walker',dict(legal=tests,single_columns=['d','ground','effective','upper','eigen_error_unscaled'],
        twin_columns=['d','chirp','cost','lower','loop_cost','aligned_EPR','transpose_EPR'],cases=out))
