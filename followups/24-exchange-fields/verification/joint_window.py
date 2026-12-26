"""A single shrinking time width for DD, CC and the two DC stresses.
Independent finite coordinate matrices versus general transfer symbols.
For the large axial sums, count both signs and all transverse momenta."""
from triple_cell import record, math, np


def compare_modes(n=5):
    a=2*np.pi/n
    s=np.sin(a)
    size=n**3
    ident=np.eye(size)
    shifts=[np.roll(ident.reshape(n,n,n,size),-1,axis=i).reshape(size,size)
            for i in range(3)]
    d=[(t-t.T)/(2*s) for t in shifts]
    f=[(t-ident)/s for t in shifts]
    sites=np.indices((n,n,n)).reshape(3,-1).T
    U=np.exp(1j*a*sites@sites.T)/math.sqrt(size)
    D=lambda x: np.sin(a*x)/s
    E=lambda x: 4*np.sin(.5*a*x)**2/s**2
    def h(b,k):
        return 1.+.5*(E(k+b)+E(k)-E(b)).sum(-1)
    def c(y):
        return np.diag(y)+sum(t.T@(((y+z@y)/2)[:,None]*t) for z,t in zip(shifts,f))
    results=[]
    for p,q,j,l in [([0,0,0],[1,0,0],0,0),([1,0,0],[0,0,0],0,0),
                    ([1,-1,0],[0,1,1],1,2),([-1,1,1],[1,1,-1],0,1)]:
        p,q=np.array(p),np.array(q)
        t=p+q
        X,N=np.exp(1j*a*sites@p),np.exp(1j*a*sites@q)
        A=X[:,None]*d[j]
        B=N[:,None]*d[l]
        H=c(N)
        err={}
        def compare(key,mat,vec):
            dest=np.ravel_multi_index(((sites+t)%n).T,(n,n,n))
            diff=np.max(abs(mat@U-U[:,dest]*vec))
            assert diff<1e-10,(key,diff)
            err[key]=float(diff)
        k=sites
        dp,dq=D(p),D(q)
        u,y,z,v=D(k),D(k+p),D(k+q),D(k+t)
        dd=A@B-B@A-(X*(d[j]@N))[:,None]*d[l]+(N*(d[l]@X))[:,None]*d[j]
        compare("DD",dd,-(z[:,j]-u[:,j]-dq[j])*u[:,l]+(y[:,l]-u[:,l]-dp[l])*u[:,j])
        cc=N[:,None]*c(X)-X[:,None]*H-sum((X*(op@N)-N*(op@X))[:,None]*op for op in d)
        compare("CC",cc,s*s/4*(E(k)@(E(q)-E(p))))
        # Coordinate variations include all cross-axis terms.
        w=N*(d[j]@X)
        pp=A*N[None,:]+N[:,None]*A.T-np.diag(X*(d[j]@N)-w)
        qq=-A.T@H-H@A-c(X*(d[j]@N)+w)
        for i in range(3):
            W=np.diag(N*(d[i]@X))
            if i==j:
                qq+=f[j].T@W@f[j]+f[j]@W@f[j].T
            else:
                qq+=d[i].T@W@d[j]+d[j].T@W@d[i]
        W=np.diag(w)
        T=shifts[j]-ident
        J=(T.T@W@T+T@W@T.T)/4
        L=(T+T.T)/(2*s)
        qq-=2*L.T@W@L
        g=.5*(E(k+t)+E(k)-E(t))
        joint=.5*s*s*g[:,j]
        ps=z[:,j]-y[:,j]-dq[j]+dp[j]
        qs=(v[:,j]*h(q,k)-u[:,j]*h(q,k+p)-(dp[j]+dq[j])*h(t,k)+
            u[:,j]*(v@dp)+v[:,j]*(u@dp))
        compare("DCpQ",qq,1j*qs)
        compare("DCpP",pp-2*J,1j*(ps-2*dp[j]*joint))
        compare("DCqP",pp,1j*ps)
        config=J+sum((b.T@J@b+b@J@b.T)/2 for b in f)
        compare("DCqQ",qq-2*config,1j*(qs-2*dp[j]*joint*h(t,k)))
        results.append(dict(p=p.tolist(),q=q.tolist(),j=j,l=l,errors=err))
    return results


def constants():
    def radial(k):
        return math.gamma((7+2*k)/2)/(2*4**((7+2*k)/2))
    return np.sqrt([4*np.pi*(1/5-2/7+1/9)*radial(0)/64,
                    4*np.pi/5*radial(0)/64,4*np.pi/5*radial(1)/4])


def axial(n):
    # X=1,Y=cos for DD, N=1,M=cos for CC, X=sin,N=1 for DC.
    a=2*np.pi/n
    s=np.sin(a)
    k=np.arange(n//2+1)
    e=4*np.sin(a*k/2)**2/s**2
    d=np.sin(a*k)/s
    m=np.where(k==0,1.,2.)
    x,y=np.triu_indices(len(k))
    wt=m[x]*m[y]*np.where(x==y,1.,2.)
    assert int(wt.sum())==n*n
    base=1.+e[x]+e[y]
    beta=np.array([.4,4/9,.5,4/7,.65])
    tau=a**beta
    out=np.zeros((len(beta),4))
    for i in k:
        at_edge=i==k[-1]
        j=i if at_edge else i+1
        v=-d[j] if at_edge else d[j]
        delta=v-d[i]
        r=base+e[i]
        t=base+e[j]
        w,z=np.sqrt(r),np.sqrt(t)
        prod=w*z
        # Hessians are evaluated before squaring, retaining the cancellation.
        g=.5*(e[i]+e[j]-e[1])
        h=base+g
        pair=s*s*g/2
        q=v*r-d[i]*t-h+2*d[i]*v
        p=1-delta
        channels=np.stack([(1-delta)*(d[i]*z-v*w),
                           s*s*e[1]/4*(e[i]*z+e[j]*w),
                           q-(p-2*pair)*prod,
                           q-2*pair*h-p*prod])
        weights=(wt*(1 if at_edge else 2)/16)/prod
        out+=np.exp(-tau[:,None]**2*(w+z)**2)@((channels**2)*weights).T
    values=np.sqrt(out)
    ratios=values[[3,3,1],[0,1,3]]/constants()
    return dict(n=n,widths=tau.tolist(),norms=values.tolist(),critical_ratios=ratios.tolist())


def run():
    general=compare_modes()
    rows=[axial(n) for n in (15,31,63,127,255,511,1023)]
    for x in rows[-2:]:
        assert max(abs(t-1.) for t in x["critical_ratios"])<.12
    a,b=[np.array(r["norms"]) for r in rows[-2:]]
    assert np.all(b[0]<a[0]) and np.all(b[2,:3]<a[2,:3]) and b[2,3]>a[2,3]
    assert b[3,2]<a[3,2] and np.all(b[4,[0,1,3]]>a[4,[0,1,3]])
    return dict(hbar=1,mass=1,full_matrix_grid=5,full_matrix_controls=general,
                columns=["DD","CC","DCp","DCq"],betas=[.4,4/9,.5,4/7,.65],
                critical_columns=["DD","CC","DCq"],asymptotic_norms=constants().tolist(),
                axial=rows)


if __name__=="__main__":
    record(run)
