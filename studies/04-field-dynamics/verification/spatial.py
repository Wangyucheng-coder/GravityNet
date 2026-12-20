"""Full three-coordinate off-shell variations and a two-center initial jet.
No use of the proposed closure formula when differentiating the Hamiltonian.
"""
from fd import *
import sympy as sp
def trial(n,order):
    u=np.arange(n)*2*math.pi/n
    x,y,z=np.meshgrid(u,u,u,indexing='ij')
    g=np.zeros((n,n,n,3,3))
    p=g.copy()
    def d(f,i): return diff(f,2*math.pi/n,1,order,i)
    for i,(a,b,c) in enumerate(((x,y,z),(y,z,x),(z,x,y))):
        j=(i+1)%3
        g[...,i,i]=1.+.14*np.sin(a+.5*i)*np.cos(b)+.07*np.cos(c+a)
        g[...,i,j]=g[...,j,i]=.059*np.cos(a+b-.7*i)+.032*np.sin(c)
        p[...,i,i]=.14*(i+1)+.18*np.cos(a+.3*i)-.12*np.sin(b+c)
        p[...,i,j]=p[...,j,i]=.19*np.cos(a-b-.25*i)+.12*np.sin(c+a)
    N=1.+.32*np.sin(x)-.19*np.sin(y-z)+.1*np.cos(z+x)
    M=1.+.25*np.sin(z+x)+.21*np.cos(y)-.23*np.sin(y+z)
    assert np.min(np.linalg.eigvalsh(g))>.5
    gi=np.linalg.inv(g); s=np.sqrt(np.linalg.det(g));p0=(p*g).sum((-1,-2))
    # Purely spatial generator without integration by parts on the lattice.
    w=np.stack([N*d(M,i)-M*d(N,i) for i in range(3)],axis=-1)
    V=np.einsum('...ij,...j->...i',gi,w)
    Lie=sum(V[...,i,None,None]*d(g,i) for i in range(3))
    corr=np.stack([d(V,i) for i in range(3)],axis=-2)@g
    Lie+=corr+corr.swapaxes(-1,-2)
    goal=(Lie*p).sum((-1,-2)).mean()
    def curv(m):
        # Variant: compute scalar directly contracting the divergence terms
        # and Christoffel products. dG is not stored as a full 5-index array.
        im=np.linalg.inv(m)
        deriv=np.stack([d(m,i) for i in range(3)],axis=-3)
        lower=.5*(deriv.swapaxes(-2,-3)+np.moveaxis(deriv,-3,-1)-deriv)
        G=np.einsum('...ab,...bij->...aij',im,lower)
        del lower,deriv
        div=sum(d(G[...,i,:,:],i) for i in range(3))
        trace=np.einsum('...iik->...k',G)
        div-=np.stack([d(trace,i) for i in range(3)],axis=-2)
        div+=np.einsum('...i,...ijk->...jk',trace,G)
        div-=np.einsum('...ijk,...kli->...jl',G,G)
        return (div*im).sum((-1,-2))
    def density(m,alpha):
        R=curv(m);v=np.sqrt(np.linalg.det(m))
        t=m@p
        return ((t*t.swapaxes(-1,-2)).sum((-1,-2))+alpha*(m*p).sum((-1,-2))**2)/v-v*R
    def bracket(alpha):
        dm=2*(g@p@g+alpha*p0[...,None,None]*g)/s[...,None,None]
        e=1e-20
        def one(a,b):
            h=density(g+1j*e*b[...,None,None]*dm,alpha)
            return np.mean(a*h.imag)/e
        return one(N,M)-one(M,N)
    a=bracket(-.5);b=bracket(-.4)
    return [int(n),float(goal),float(a),float(abs(a-goal)),float(abs(b-goal))]
def midpoint():
    x,y,z=sp.symbols("x y z", real=True)
    h=sum(1/(2*sp.sqrt((x-k)**2+y*y+z*z)) for k in (-1,1))
    psi=1+h;N=(1-sp.Rational(2,3)*h)/psi
    pt={x:0,y:0,z:0}
    H=sp.hessian(psi,(x,y,z)).subs(pt)
    L=sp.hessian(N,(x,y,z)).subs(pt)
    assert all(f.diff(a).subs(pt)==0 for a in (x,y,z) for f in (psi,N))
    R=-2*(H+sp.eye(3)*sp.trace(H))/psi.subs(pt)
    Kt=L-N.subs(pt)*R
    gtt=2*N.subs(pt)*Kt
    g=psi.subs(pt)**4*sp.eye(3)
    tidal=g.inv()*R
    tau=sp.symbols('tau')
    temp=g+tau**2*gtt/2
    C=sp.sqrt(temp.det())*temp.inv()
    Ctt=C.diff(tau,2).subs(tau,0)
    assert Kt==sp.diag(-sp.Rational(1,2),sp.Rational(1,4),sp.Rational(1,4))
    assert Ctt==sp.diag(sp.Rational(1,24),-sp.Rational(1,48),-sp.Rational(1,48))
    return dict(N=str(N.subs(pt)),g=str(g[0,0]),tidal2=str(sp.trace(tidal**2)),**{
      n:list(map(str,q.diagonal())) for n,q in [('Ric',R),('Kt',Kt),('gtt',gtt),('Ctt',Ctt),('tidal',tidal)]})
def main():
    if Path('spatial.json').exists():raise FileExistsError('Choose a fresh directory.')
    print("BEGIN SPATIAL",os.getpid(),flush=True)
    out=dict(midpoint=midpoint(),cols=['n','D','bracket','absolute_error','wrong_trace_error'])
    for order in (2,4):
        tbl=[]
        for n in (8,12,18,27,40):
            r=trial(n,order);tbl.append(r)
            print(order,n,'%.4g'%r[3],'%.4g'%r[4],flush=True)
        assert abs(r[1])>1e-5 and tbl[-1][3]<tbl[-2][3]*.75
        assert r[4]>r[3]*3
        out['stencil'+str(order)]=tbl
    save("spatial",out)
if __name__=='__main__':main()
