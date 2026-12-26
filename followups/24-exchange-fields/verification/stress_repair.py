"""Check a local, coupling-independent improvement of the scalar metric vertex.
All densities refer to a flat reference chart and the indicated free vacuum.
"""
from triple_cell import record, np, math, norm
from three_brackets import operators, direct_3d


def local_terms(shift,h,weight):
    one=np.eye(len(shift))
    W=np.diag(weight)
    a=shift-one
    b=one-shift.T
    pen=(a.T @ W @ a+b.T @ W @ b)/4
    curvature=(a-b)/(2*h)
    return pen,curvature.T @ W @ curvature


def full_grid():
    n=5
    h=np.sin(2*np.pi/n)
    count=n**3
    ident=np.eye(count)
    shift=[np.roll(ident.reshape(n,n,n,count),-1,axis=j).reshape(count,count)
           for j in range(3)]
    der=[(u-u.T)/(2*h) for u in shift]
    edges=[(u-ident)/h for u in shift]
    w,u=np.linalg.eigh(ident+sum(z.T @ z for z in edges))
    qq=(u/np.sqrt(w)) @ u.T/2
    pp=(u*np.sqrt(w)) @ u.T/2
    rng=np.random.default_rng(725)
    x=rng.normal(size=(3,count))
    lapse=rng.normal(size=count)
    corrected=[]
    for variant in ("momentum","configuration"):
        total=0.
        for i in range(3):
            z,curv=local_terms(shift[i],h,lapse*(der[i] @ x[i]))
            if variant=="momentum":
                total+=np.trace(pp @ z)+np.trace(qq @ curv)
            else:
                pure=curv+z+sum((y.T @ z @ y+y @ z @ y.T)/2 for y in edges)
                total+=np.trace(qq @ pure)
        corrected.append(float(total))
    old=direct_3d()
    assert max(abs(z-old["defect"]) for z in corrected)<1e-9
    return dict(n=n,old=old["defect"],corrections=corrected,
                after=[float(old["defect"]-z) for z in corrected])


def compare(n,tau=.35):
    a=2*np.pi/n
    h=np.sin(a)
    k=a*np.arange(n)
    e2=4*np.sin(k/2)**2/h**2
    extra=(1+e2[:,None]+e2[None,:]).ravel()
    shift=np.roll(np.eye(n),-1,axis=0)
    der=(shift-shift.T)/(2*h)
    weight=np.cos(k)*(der @ np.sin(k))
    kt,curv=local_terms(shift,h,weight)
    f=(shift-np.eye(n))/h
    along=(f.T @ kt @ f+f @ kt @ f.T)/2
    fun=operators(n)
    zero=np.zeros_like(kt)
    def hess(v,kind):
        a=fun(v)[2]
        if kind=="momentum":
            return a-2*np.block([[curv,zero],[zero,kt]])
        if kind=="configuration":
            return a-2*np.block([[curv+v*kt+along,zero],[zero,zero]])
        return a
    def transform(a):
        return np.fft.fft(np.fft.ifft(a,axis=1),axis=0)
    def one(kind):
        subs=[]
        a,b=hess(0.,kind),hess(1.,kind)
        mask=abs(np.rint(np.fft.fftfreq(n)*n))<=2
        pick=mask[(np.arange(n)[:,None]-np.arange(n)[None,:])%n]
        i,j=np.where(pick)
        for z in (a,b-a):
            x=transform(z[:n,:n])
            p=transform(z[n:,n:])
            assert max(np.max(abs(m[~pick])) for m in (x,p))<1e-8
            subs.append((x[i,j],p[i,j]))
        accum=0.
        means=[]
        for first in range(0,len(extra),192):
            t=extra[first:first+192,None]
            u,v=np.sqrt(e2[i]+t),np.sqrt(e2[j]+t)
            qq,pp=(z0+t*z1 for z0,z1 in zip(*subs))
            means.append(float(np.sum((qq/u+pp*u)[:,i==j]).real/4))
            pair=qq/np.sqrt(u*v)-pp*np.sqrt(u*v)
            accum+=float(np.sum(abs(pair)**2*np.exp(-tau**2*(u+v)**2))/8)
        return dict(vacuum_mean=math.fsum(means),filtered_pair=math.sqrt(accum))
    ob={k:one(k) for k in ("old","momentum","configuration")}
    for k in ("momentum","configuration"):
        assert abs(ob[k]["vacuum_mean"]/ob["old"]["vacuum_mean"])<1e-12
    return dict(n=n,**ob)


def run():
    direct=full_grid()
    grid=[compare(n) for n in (7,15,31,63,127)]
    assert grid[-1]["configuration"]["filtered_pair"]<grid[-2]["configuration"]["filtered_pair"]
    return dict(random=direct,grid=grid)


if __name__=="__main__":
    record(run,("three_brackets.py",))
