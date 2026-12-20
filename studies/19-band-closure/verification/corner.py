"""Corner-sampled real rotations on staggered grids.
All quantities have integer storage indices; a bit marks a half-cell shift.
This file does not import the continuum generator or constraint targets.
"""
from link_core import *
import itertools
def b(i):return 1<<i
def tensor9(f):
    return t.stack([t.stack([f(i,j) for j in range(3)],-1) for i in range(3)],-2)
def sample(z,source,target):
    """Centered interpolation between distinct subgrids."""
    for i in range(3):
        if (source^target)&b(i):
            z=.5*(z+nxt(z,i,-1 if source&b(i) else 1))
    return z
def dx(z,source,i,a):
    return (z-nxt(z,i,-1))/a if source&b(i) else (nxt(z,i)-z)/a
def pos(i,j):return b(i)^b(j)
def place(A,tag,target):
    return tensor9(lambda i,j:sample(A[...,i,j],tag^pos(i,j),target))
def frame(g):
    # Local real frame with e^T e=g and derivative h/2 at g=I.
    # Use scalar triangular formulas to avoid a degenerate eigendecomposition.
    u=g[...,0,0].sqrt()
    y=g[...,0,1]/u;z=g[...,0,2]/u
    w=(g[...,1,1]-y*y).sqrt()
    a=(g[...,1,2]-y*z)/w
    r=(g[...,2,2]-z*z-a*a).sqrt()
    if not t.isfinite(r).all():raise ValueError("not positive definite")
    f=t.stack([v3(u,y,z),v3(0*u,w,a),v3(0*u,0*u,r)],-2)
    V=(f-T(f))*.25
    return (I-V)@T(invT(I+V))@f
def bundle(g,a):
    # e carries internal row and spatial column. d_i e_j and d_j e_i coincide
    # on the staggered grid with parity b(i) xor b(j) xor b(A).
    ev={p:frame(place(g,0,p)) for p in (0,3,5,6)}
    e=tensor9(lambda j,k:ev[pos(j,k)][...,j,k])
    def curl(j,k):
        m,n=(k+1)%3,(k+2)%3
        return dx(e[...,j,m],pos(j,m),n,a)-dx(e[...,j,n],pos(j,n),m,a)
    B=tensor9(curl)
    def solve(p):
        f=place(e,0,p);u=place(B,7,p)
        X=(u@T(f))/det(f)[...,None,None]
        return (.5*X.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None]*I-T(X))@f
    G={p:solve(p) for p in (1,2,4,7)}
    gamma=tensor9(lambda i,j:G[7^pos(i,j)][...,j,i])
    def curv(k,m):
        i,j=(k+1)%3,(k+2)%3
        return dx(gamma[...,j,m],7^pos(j,m),i,a)-dx(gamma[...,i,m],7^pos(i,m),j,a)
    return gamma,tensor9(curv)

def corner(x,p,tags):
    for i in range(3):
        if p&tags&b(i):x=nxt(x,i,-1)
    return x
def corners(A,par):
    # Stacking as a batch makes the eight sign choices local and explicit.
    def entry(i,j):
        f=A[...,i,j];p=par^pos(i,j)
        return t.stack([corner(f,p,s) for s in range(8)],0)
    return tensor9(entry)
def star(u,v,a):
    """Four signed rotations via the exact quaternion identity."""
    X=cross(u,v)
    D=(1+.25*a*a*(u*u).sum(-1))*(1+.25*a*a*(v*v).sum(-1))
    return X*((1-(a**4/8)*(X*X).sum(-1)/D)/D)[...,None]
def density(g,p,phi,u,a,sector=-1):
    gam,F=bundle(g,a)
    f=corners(g,0)
    e=frame(f)
    volume0=det(e)
    m=corners(p,0)
    K=(2*f@m-(f*m).sum((-2,-1))[...,None,None]*I)@T(e)/volume0[...,None,None]
    G=corners(gam,7)
    X=G+K;Y=G-K
    def circ(W,Z):return star(W.roll(-1,-2),Z.roll(1,-2),a)
    R=.5*(circ(X,Y)+circ(Y,X)) if sector==-1 else .5*(circ(X,X)+circ(Y,Y))
    gravity=((R+corners(F,0))*T(e)).sum((-2,-1))
    df=t.stack([v3(*(corner(dx(phi,0,i,a),b(i),s) for i in range(3))) for s in range(8)],0)
    amp=(invT(e)@df[...,None]).squeeze(-1)
    matter=.5*(u*u/volume0+volume0*(amp*amp).sum(-1))
    return (gravity+matter).mean(0)
