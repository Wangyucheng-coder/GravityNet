"""Direct evolution and independent four-dimensional Ricci residual.
Spatial coordinate order (z,x,y), spacetime order (t,z,x,y).
"""
from fd import *
from scipy.special import j0,j1
def target(z,t):
    A=.67
    a=A*j0(t);b=A*j1(t)
    lam=t*t*(a*a+b*b)/2-t*a*b*np.cos(z)**2
    return np.array([a*np.cos(z),0*z,-b*np.cos(z),0*z,lam])
def metric(t,state,frozen=False):
    P,Q,u,v,lam=state
    m=np.zeros((len(P),4,4));e=np.exp(P)
    r=np.exp((0 if frozen else lam)/2)/np.sqrt(t)
    m[:,0,0]=-r;m[:,1,1]=r
    m[:,2,2]=t*e;m[:,2,3]=m[:,3,2]=t*e*Q
    m[:,3,3]=t*(1/e+e*Q**2)
    return m
def conn(g,dg):
    # dg[n, l, a, b] = d_l g_ab
    lower=(dg.transpose(0,2,1,3)+dg.transpose(0,2,3,1)-dg)/2
    return np.einsum('nab,nblm->nalm',np.linalg.inv(g),lower)
def ricci(slice9,dt,dz,order):
    # Every derivative comes from metric samples. No P/Q equations used here.
    # Nine slices are retained so that Gamma has a centered stencil as well.
    N=len(slice9[0])
    gam=[]
    for i in range(2,7):
        d=np.zeros((N,4,4,4))
        d[:,0]=diff(slice9,dt,1,order,0)[i]
        d[:,1]=diff(slice9[i],dz,1,order,0)
        gam.append(conn(slice9[i],d))
    gam=np.array(gam);G=gam[2]
    dG=np.zeros((N,4,4,4,4))
    dG[:,0]=diff(gam,dt,1,order,0)[2]
    dG[:,1]=diff(G,dz,1,order,0)
    ans=(np.einsum('naamv->nmv',dG)-np.einsum('nvama->nmv',dG)+
         np.einsum('naab,nbmv->nmv',G,G)-np.einsum('navb,nbma->nmv',G,G))
    assert np.all(np.isfinite(ans))
    return peak(ans),peak(ans[:,0,0]),peak(ans[:,2:,2:]),peak(ans-ans.transpose(0,2,1))
def run(n,kind,order):
    z=np.arange(n)*2*math.pi/n;dz=2*math.pi/n;dt=1/n
    def d(a,b=1):return diff(a,dz,b,order)
    if kind=='bessel':
        Y=target(z,1.)
    else:
        Y=np.array([.45*np.cos(z)+.07*np.cos(3*z),.32*np.sin(2*z),z*0,z*0,z*0])
    def rhs(t,f):
        P,Q,u,v,l=f;px=d(P);qx=d(Q);r=np.exp(2*P)
        return np.array([u,v,d(P,2)-u/t+r*(v*v-qx*qx),
                         d(Q,2)-v/t-2*(u*v-px*qx),t*(u*u+px*px+r*(v*v+qx*qx))])
    series=[];lamerr=0.;times=[]
    for j in range(n+5):
        t=1+j*dt
        if j%(n//4)==0 and j<=n:
            P,Q,u,v,l=Y
            grad=d(l)-2*t*(u*d(P)+np.exp(2*P)*v*d(Q))
            lamerr=max(lamerr,peak(grad))
            if n==256 and order==4:
                # small record of the orbit metric, sufficient for plotting
                times.append([t,float(P[0]),float(Q[n//8]),float(l[0]),float(l[n//8])])
        if j>=n-4:series.append(Y.copy())
        if j==n:final=Y.copy()
        if j==n+4:break
        a=rhs(t,Y);b=rhs(t+dt/2,Y+dt*a/2);c=rhs(t+dt/2,Y+dt*b/2);e=rhs(t+dt,Y+dt*c)
        Y=Y+(dt/6)*(a+2*b+2*c+e)
    def residual(bad):
        gs=np.array([metric(2.+(i-4)*dt,m,bad) for i,m in enumerate(series)])
        return ricci(gs,dt,dz,order)
    fields=peak(final-target(z,2.)) if kind=='bessel' else None
    r=residual(False); rbad=residual(True)
    # Rebuild spatial g from the actual conductivity tensor.
    g=metric(2.,final)[:,1:,1:]
    C=np.sqrt(np.linalg.det(g))[:,None,None]*np.linalg.inv(g)
    inv=peak(g-np.linalg.det(C)[:,None,None]*np.linalg.inv(C))
    assert inv<1.e-10
    row=dict(n=n,ricci=r[0],tt=r[1],transverse=r[2],skew=r[3],frozen_ricci=rbad[0],
             spatial_constraint=lamerr,g_from_C=inv)
    if fields is not None:row["analytic"]=fields
    if times:row['witness']=times
    return final,row
def main():
    if Path('gowdy.json').exists():raise FileExistsError("Use a fresh folder")
    print("START_GOWDY",os.getpid(),flush=True)
    records={}
    for kind in ('bessel','mixed'):
        for order in (2,4):
            table=[];prev=None
            for n in (32,64,128,256,512):
                Y,row=run(n,kind,order)
                if prev is not None:row['coarse']=peak(prev-Y[:,::2])
                prev=Y;table.append(row)
            print(kind,order,table[-1]['ricci'],table[-1]['spatial_constraint'],table[-1]['coarse'],table[-1].get('analytic'),table[-1]['frozen_ricci'],flush=True)
            assert table[-1]["ricci"]*2.8<table[-2]["ricci"]
            assert table[-1]['coarse']*2.8<table[-2]['coarse']
            assert table[-1]["frozen_ricci"]>.01
            if order==4:
                assert table[-1]['ricci']<1.e-4 and table[-1]['spatial_constraint']<1.e-5
                if kind=='bessel':assert table[-1]['analytic']<1.e-7
            records[kind+str(order)]=table
    save('gowdy',records)
if __name__=='__main__':main()
