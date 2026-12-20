"""Oriented area bundles on a cubic graph. This module contains no curvature
target, Lie derivative, preselected kinetic term or reference metric evolution.
All 3x3 operations are batched. Use CPU tensors in double precision.
"""
from fd import *
import torch as t
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
I=t.eye(3)
def T(x):return x.transpose(-1,-2)
def v3(x,y,z):return t.stack((x,y,z),-1)
def cross(x,y):return t.linalg.cross(x,y,dim=-1)
def skew(u):
    x,y,z=u.unbind(-1)
    w=0*x
    return t.stack((v3(w,-z,y),v3(z,w,-x),v3(-y,x,w)),-2)
def axial(x):
    a=.5*(x-T(x))
    return v3(a[...,2,1],a[...,0,2],a[...,1,0])
def cofactor(a):return cross(a.roll(-1,-2),a.roll(1,-2))
def det(a):return (cofactor(a)[...,0,:]*a[...,0,:]).sum(-1)
def invT(a):
    c=cofactor(a)
    return c/((c[...,0,:]*a[...,0,:]).sum(-1)[...,None,None])
def nxt(f,i,s=1):return f.roll(-s,i)
def d(f,i,h):return (nxt(f,i)-nxt(f,i,-1))/(2*h)
def polar(m,steps=4):
    # Polar Newton iteration, smooth also at coincident singular values.
    for _ in range(steps):m=.5*(m+invT(m))
    return m
def cayley(w):
    # Approximate exp([w]x) to O(|w|^3) with exact inverse at -w.
    p=.5*skew(w)
    return (I+p)@T(invT(I-p))
def volume(E):return det(E).sqrt()
def conduct(E):
    return (E@T(E))/volume(E)[...,None,None]
def geom(E,h,steps=4):
    # E[i,A] is spatial direction i, internal vector component A.
    v=volume(E)
    e=v[...,None,None]*T(invT(E))
    g=T(e)@e
    inv=E/v[...,None,None]
    dg=t.stack([d(g,j,h) for j in range(3)],-3)
    links=[]
    for i in range(3):
        u=dg[...,i,:] # u[...,j,k] = finite derivative j of g_ik
        B=.5*g+.25*h*(T(u)-u)
        M=T(inv)@(B+nxt(B,i))@nxt(inv,i)
        links.append(polar(M,steps))
    # cofactor(E)[k] / v = (E[i] cross E[j]) / v for cyclic (i,j,k).
    return links,cofactor(E)/v[...,None,None]
def charged(base,K,h,sign):
    U=[]
    for i in range(3):
        hK=cayley(sign*.5*h*K[...,i,:])
        U.append(hK@base[i]@nxt(hK,i))
    return U
def face(U,V,i,j):
    # Signed sum of the four plaquettes at a common base point.
    f=0.
    for s,A in [(1,U[i]),(-1,T(nxt(U[i],i,-1)))]:
        for z,B in [(1,V[j]),(-1,T(nxt(V[j],j,-1)))]:
            W=(A@nxt(B,i,s))@T(B@nxt(A,j,z))
            f=f+(s*z)*axial(W)
    return f/4
def density(U,V,weight,h):
    out=0.
    for i,j,k in ((0,1,2),(1,2,0),(2,0,1)):
        out=out+(weight[...,k,:]*face(U,V,i,j)).sum(-1)
    return out/(h*h)
def loop(G,K,h,sector=-1,even=True):
    # sector=-1 means opposite charges, sector=1 means equal charges.
    base,weight=G
    U=charged(base,K,h,1)
    if not even and sector==1:return density(U,U,weight,h)
    V=charged(base,K,h,-1)
    a=density(U,V if sector==-1 else U,weight,h)
    if not even:return a
    b=density(V,U if sector==-1 else V,weight,h)
    return .5*(a+b)
def scalar(E,phi,p,h):
    v=volume(E)
    q=v3(*(d(phi,j,h) for j in range(3)))
    a=(q.unsqueeze(-2)@E).squeeze(-2)
    return .5*(p*p+(a*a).sum(-1))/v
