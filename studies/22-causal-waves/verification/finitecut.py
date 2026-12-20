"""Noncommuting continuous-variable gates on 41 causal cuts.
All finite gates use the three local truncated oscillator matrices, not interpolated histories.
"""
from cutgraph import *
from scipy.linalg import expm,eigh
def moves():
    W=words(10,4);idx={v:i for i,v in enumerate(W)}
    E=[]
    for i,w in enumerate(W):
        for j in range(1,10):
            if w[j]+2<=4 and w[j-1]==w[j+1]==w[j]+1:
                E.append((i,idx[w[:j]+(w[j]+2,)+w[j+1:]],j-4,w[j]))
    assert (len(W),len(E))==(41,83)
    return W,E
def local(d):
    b=np.diag(np.sqrt(np.arange(1.,d)),1)
    x=(b+b.T)/math.sqrt(2);p=(b-b.T)/(1j*math.sqrt(2))
    q,U=eigh(x)
    P=U.T@p@U
    dilation=U.T@((x@p+p@x)*.5)@U
    flip=U.T@np.diag((-1.)**np.arange(d))@U
    freq,V=eigh(P)
    return q,U,dilation,flip,freq,V
def layer(z,pos,r,op):
    if pos not in (0,1,2):return z.copy()
    q,U,scale,flip,freq,V=op
    d=len(q)
    S=expm(-1j*math.log(r)*scale)@flip
    # In the q basis the two control registers are never shifted.
    u=z.reshape(d,d,d,-1).swapaxes(0,pos)
    T=(V.conj().T@S@u.reshape(d,-1)).reshape(u.shape)
    if pos==1:offset=.5*(1+r)*(q[:,None]+q[None,:])
    else:offset=(1+r)*q[:,None]
    T*=np.exp(-1j*freq[:,None,None]*offset[None,:,:])[...,None]
    return (V@T.reshape(d,-1)).reshape(u.shape).swapaxes(0,pos).reshape(z.shape)
def report(d):
    W,E=moves()
    op=local(d)
    q,U=op[:2]
    y=np.array([.24,-.31,.18])
    def seed(u):
        coeff=np.r_[1.,np.cumprod(u/np.sqrt(2*np.arange(1,d)))]
        return U.T@coeff/np.linalg.norm(coeff)
    s=np.kron(np.kron(seed(y[0]),seed(y[1])),seed(y[2])).astype(complex)
    states={0:s};mats={0:np.eye(3)};drift=0.
    gap=None
    if d==3:
        I=np.eye(d**3)
        L=np.zeros((len(W)*len(I),)*2,complex)
        lap=np.zeros((len(W),len(W)))
    for i,j,pos,height in E:
        t=1.+.3*(height+1);r=(t-.15)/(t+.15)
        if d==3:
            A=layer(I,pos,r,op)
            assert peak(A.conj().T@A-I)<1e-11
            a=slice(len(I)*i,len(I)*(i+1));b=slice(len(I)*j,len(I)*(j+1))
            L[a,a]+=.5*I;L[b,b]+=.5*I;L[b,a]-=.5*A;L[a,b]-=.5*A.conj().T
            lap[i,i]+=.5;lap[j,j]+=.5;lap[i,j]-=.5;lap[j,i]-=.5
        dest=layer(states[i],pos,r,op) if pos in (0,1,2) else states[i]
        if j in states:
            drift=max(drift,float(np.linalg.norm(dest-states[j])))
        else:
            states[j]=dest
            M=mats[i].copy()
            if pos in (0,1,2):
                M[pos]=-r*M[pos]+.5*(1+r)*(M[abs(pos-1)]+M[pos+1 if pos<2 else 1])
            mats[j]=M
    if d==3:
        values=np.linalg.eigvalsh(L)
        target=np.repeat(np.linalg.eigvalsh(lap),len(I))
        gap=[len(values),int(np.count_nonzero(abs(values)<1e-10)),float(values[len(I)]),peak(values-target)]
        assert gap[1]==27 and gap[-1]<1e-10
    X=np.array(np.meshgrid(q,q,q,indexing='ij')).reshape(3,-1)
    errors=np.zeros(4);seen={}
    for i,v in states.items():
        f=mats[i];r=f@y;prob=abs(v)**2;z=X@prob
        hist=tuple(W[i][4:7])
        var=np.diag(f@f.T)/2
        errors=np.maximum(errors,[abs(prob.sum()-1),peak(z-r),peak((X*X)@prob-z*z-var),drift])
        for axis,t in enumerate(hist):
            if (axis,t) in seen:assert abs(z[axis]-seen[axis,t])<1e-9
            seen[axis,t]=float(z[axis])
    assert len(states)==len(W) and drift<1e-9 and errors[0]<1e-9
    tv=[seen[0,k] for k in (0,2,4)]
    return [d,errors.tolist(),tv,gap]
if __name__=='__main__':
    if Path('finitecut.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('FINITECUT',os.getpid(),flush=True)
    out=[]
    for d in (3,6,12,24,36,48,64):
        if time.perf_counter()-t0>210:raise TimeoutError()
        a=report(d);out.append(a)
        print('F',d,a[1],flush=True)
    save('finitecut',dict(rows=out,columns=['levels','errors','first_field','spectrum'],
         error_columns=['norm','mean','variance','path_order'],
         spectral_columns=['dimension','zero_count','gap','mismatch']),('cutgraph.py',))
