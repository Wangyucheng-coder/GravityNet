"""Canonical matrices for polarized Gowdy. Finite Jacobians for the nonlinear comparison."""
from diamond22 import *
def symplectic(n,steps):
    m=n+1
    h=math.pi/n
    W=np.ones(m);W[[0,-1]]=.5
    D=np.diff(np.eye(m),axis=0)
    K=D.T@D
    J=np.kron(np.array([[0.,1.],[-1.,0.]]),np.eye(m))
    I=np.eye(2*m);q,p=I[:m],I[m:]
    Z=[q.copy()]
    err=np.zeros(8)
    for j in range(steps+1):
        time=1+j*h
        p=p-time*K@q
        q=q+p/((time+.5*h)*W[:,None])
        Z.append(q.copy())
        A=np.vstack([q,p])
        err[0]=max(err[0],peak(A@J@A.T-J))
        err[1]=max(err[1],peak(Z[-2]@J@Z[-1].T-np.diag(1/W)/(time+.5*h)))
    even=np.arange(m)%2==0
    a=np.where(even[:,None],Z[0],Z[1])
    b=np.where(even[:,None],Z[1],-Z[0])*W[:,None]*(1+.5*h)
    initial=np.vstack([a,b])
    # Product minimum-uncertainty Gaussian in the original canonical variables.
    C=np.diag(np.r_[np.linspace(.2,.4,m),.25/np.linspace(.2,.4,m)])
    G=initial@C@initial.T
    for t in range(1,steps+1):
        mid=1+t*h;wm=mid-.5*h;wp=mid+.5*h;r=wm/wp
        low=(np.arange(m)+t)%2==1
        F=np.eye(m)
        for i in np.flatnonzero(low):
            l=abs(i-1);u=i+1 if i<n else n-1
            F[i,i]=-r;F[i,l]+=.5*(1+r);F[i,u]+=.5*(1+r)
            A,B,C1,E=Z[t-1][i],Z[t][l],Z[t][u],Z[t+1][i]
            block=np.array([A,B,C1,E])
            err[2]=max(err[2],peak(block@J@block.T))
            cost=lambda x,y,w:w*np.outer(x-y,x-y)/h
            loop=cost(A,B,wm)+cost(B,E,wp)-cost(A,C1,wm)-cost(C1,E,wp)
            err[3]=max(err[3],peak(loop))
        FinvT=np.linalg.inv(F).T
        a=F@a;b=FinvT@b
        orig=np.where(low[:,None],Z[t+1],Z[t])
        other=np.where(low[:,None],-Z[t],Z[t+1])*W[:,None]*wp
        err[4]=max(err[4],peak(a-orig))
        err[5]=max(err[5],peak(b-other))
        G=block_diag(F,FinvT)@G@block_diag(F.T,FinvT.T)
        ref=np.vstack([orig,other])
        err[6]=max(err[6],peak(G-ref@C@ref.T))
        err[7]=max(err[7],peak(ref@J@ref.T-J))
    assert peak(err)<1.e-8
    return [n,steps,*err.tolist()]
from scipy.linalg import block_diag
def jacobian(A,B,C,r,dx):
    def move(x):
        z=next3(lift(*x),B,C,r)
        return np.array(coord(z))
    def column(e):
        return (8*(move(A+dx*e)-move(A-dx*e))-(move(A+2*dx*e)-move(A-2*dx*e)))/(12*dx)
    J=np.stack([column(v) for v in np.eye(2)],1)
    dst=move(A)
    return dst,abs(np.linalg.det(J))*math.exp(dst[0]-A[0])
def check(r):
    A=np.array([.28,-.46]);D=np.array([-.33,.72])
    X=lift(*A);Z=lift(*D);s=dot(X,Z)
    pred=r*r*(s+r)/(1+r*s)
    data=[]
    for q,w,x,y in ((A,D,X,Z),(D,A,Z,X),(A,A,X,X),(D,D,Z,Z)):
        M=unit(y+r*x)
        dst,v=jacobian(q,M,M,r,2.e-4)
        assert peak(dst-w)<1e-11
        data.append(v)
    ratio=data[0]*data[1]/(data[2]*data[3])
    assert abs(data[0]-pred)<1e-8 and abs(ratio-((s+r)/(1+r*s))**2)<1.e-8
    return [r,float(s),float(pred),float(data[0]),float(ratio)]
if __name__=='__main__':
    if Path('polarq.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('POLARQ',os.getpid(),flush=True)
    tests=[symplectic(n,n//2) for n in (4,8,16,32,64)]
    jac=[check(r) for r in (.5,.7,.9,.99,1.)]
    print(tests[-1],jac[0],flush=True)
    save('polarq',dict(cases=tests,columns=['N','time_steps','canonical','unequal_time',
        'commuting_diamond','operator_curl','coordinate','conjugate','gaussian','mixed_canonical'],
        jacobian=jac,jac_columns=['ratio','c','predicted','measured','factor_cross_ratio']),
        ('diamond22.py',))
