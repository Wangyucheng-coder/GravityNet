"""Local characteristic updates in a reflection-even Gowdy sector. All phases are evolved."""
from fd import *
from scipy.special import j0,j1
def dot(X,Y):return X[...,0]*Y[...,0]-(X[...,1:]*Y[...,1:]).sum(-1)
def lift(P,Q):
    u=.5*np.exp(P)*Q*Q
    return np.stack([np.cosh(P)+u,np.sinh(P)-u,np.exp(P)*Q],-1)
def coord(X):return np.log(X[...,0]+X[...,1]),X[...,2]/(X[...,0]+X[...,1])
def unit(Y):return Y/np.sqrt(dot(Y,Y))[...,None]
def square(X,Y):return -dot(X-Y,X-Y)
def next3(A,B,C,r):
    M=unit(B+C)
    z=dot(A,M)
    return (np.sqrt(1+r*r*(z*z-1))+r*z)[...,None]*M-r*A
def action(A,B,C,X,r):
    Y=(1+r)*.5*(B+C)-r*A
    z=dot(X,Y)
    return Y+(np.sqrt(1+z*z-dot(Y,Y))-z)[...,None]*X
def wave(t,z,a,k,sine=False):
    U=a*j0(k*t);V=a*k*j1(k*t)
    r=np.sin(k*z) if sine else np.cos(k*z)
    l=.5*t*t*(k*k*U**2+V**2)-t*U*V*r*r
    return U*r,V,l
def reference(t,z,pol):
    rho=.7
    u,_,w=wave(t,z,.025,3)
    f=rho*np.log(t)+u
    lf=2*rho**2*np.log(t)+4*rho*u+2*w
    S,V,l=wave(t,z,.69,2,not pol)
    if pol:return S,S*0,f,l+lf
    return -np.log(t*np.cosh(S)),t*V*.5*np.cos(2*z),f,l+np.log(t)+2*np.log(np.cosh(S))+lf
def simulate(N,pol):
    h=math.pi/N;z=h*np.arange(N+1)
    jm=np.abs(np.arange(N+1)-1);jp=np.r_[np.arange(1,N+1),N-1]
    odd=(np.arange(N+1)%2)==1
    def initial(t):
        P,Q,f,l=reference(t,z,pol)
        return P if pol else lift(P,Q),f,l
    A,a,u=initial(1.);X,x,v=initial(1+h)
    def dist(A,B):return (A-B)**2 if pol else square(A,B)
    def link(A,B,a,b,w):return (w/h)*(dist(A,B)+2*(a-b)**2)
    def seed():
        Y=np.where(odd,X,A) if pol else np.where(odd[:,None],X,A)
        s=np.where(odd,x,a)
        edges=(1-2*odd[:-1].astype(int))*link(Y[:-1],Y[1:],s[:-1],s[1:],1+h/2)
        return u[0]+np.r_[0.,np.cumsum(edges)]
    L=seed()
    pre=peak(L-np.where(odd,v,u))
    curl=reverse=wrong=varerr=norm=paths=0.;small=10.;errors=np.zeros(4)
    for m in range(1,N//2):
        t=1+m*h
        wp=t+h/2;wm=t-h/2;r=wm/wp
        B,C=X[jp],X[jm];b,c=x[jp],x[jm]
        if pol:
            D=(1+r)*(B+C)*.5-r*A
            rev=(1+1/r)*(B+C)*.5-A*0-D/r
            bad=B+C-A
        else:
            D=next3(A,B,C,r)
            rev=next3(D,B,C,1/r)
            norm=max(norm,peak(dot(D,D)-1))
            bad=next3(A,B,C,1.)
            var=action(A,B,C,X,r)
            varerr=max(varerr,peak((wm*(dist(A,B)-dist(A,C))+wp*(dist(var,B)-dist(var,C)))/h))
        d=(1+r)*(b+c)*.5-r*a
        reverse=max(reverse,peak(rev-A))
        lhs=link(A,B,a,b,wm)+link(B,D,b,d,wp)
        rhs=link(A,C,a,c,wm)+link(C,D,c,d,wp)
        curl=max(curl,peak(lhs-rhs))
        wrong=max(wrong,peak((wm*(dist(A,B)-dist(A,C))+wp*(dist(bad,B)-dist(bad,C)))/h))
        small=min(small,float(np.minimum(d-b,d-c).min()/h))
        fromR=L[jp]+link(B,D,b,d,wp)
        fromL=L[jm]+link(C,D,c,d,wp)
        idx=(np.arange(N+1)+m)%2==1
        paths=max(paths,peak((fromR-fromL)[idx]))
        L[idx]=.5*(fromR+fromL)[idx]
        P,Q,f,l=reference(t+h,z,pol)
        read=(D,np.zeros_like(D)) if pol else coord(D)
        errors=np.maximum(errors,[peak(read[0]-P),peak(read[1]-Q),peak(d-f),peak((L-l)[idx])])
        A,X=X,D;a,x=x,d
    assert max(curl,reverse,paths,norm)<1e-8 and small>0 and wrong>1e-10
    if not pol:assert varerr>1e-13
    return [N,pre,*errors.tolist(),curl,paths,reverse,norm,wrong,varerr,small]
if __name__=='__main__':
    if Path('diamond22.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('DIAMOND22',os.getpid(),flush=True)
    out=[]
    for pol in (True,False):
        rows=[]
        for n in (16,32,64,128,256,512):
            if time.perf_counter()-t0>210:raise TimeoutError()
            z=simulate(n,pol);rows.append(z)
            print('D',pol,n,*['%.4g'%z[i] for i in [2,3,5,6,11]],flush=True)
        out.append(rows)
    save('diamond22',dict(polarized=out[0],coupled=out[1],
         cols=['N','seed_lambda','P','Q','scalar','lambda','local_curl','path_difference',
               'inverse','hyperboloid','no_expansion','other_variational_curl','clock_min']))
