"""Classical time stepping of the full plaquette with two translational symmetries.
The right hand side knows no wave solution, no Bessel functions and no data at t>1.
"""
from link_core import *

def view(U):
    E,K,f,p=U
    v=volume(E)
    e=v[...,None,None]*T(invT(E))
    return T(e)@e,v

def lapse(U):
    return view(U)[0][...,0,0].sqrt()

def field(U,a,sign=-1,gradmatter=True):
    E,K,f,p=U
    H=loop(geom(E,a),K,a,sector=sign)
    return H+scalar(E,f if gradmatter else f*0,p,a)

def rhs(U,a,sign=-1,gradmatter=True,feedback=True):
    y=[v.detach().requires_grad_(True) for v in U]
    n=lapse(y)
    assert float(n.detach().min())>.05 and float(n.detach().max())<2.
    # feedback=True means that the lapse is varied as part of the Hamiltonian.
    if not feedback:n=n.detach()
    F=((n*field(y,a,sign,gradmatter))).sum()
    e,k,f,p=t.autograd.grad(F,y)
    return [-k,e,p,-f]

def step(U,a,dt,sign=-1,gradmatter=True,feedback=True):
    def slope(w):return rhs(w,a,sign,gradmatter,feedback)
    def add(a,r):return [v+dt*r*j for v,j in zip(U,a)]
    k1=slope(U);k2=slope(add(k1,.5));k3=slope(add(k2,.5));k4=slope(add(k3,1.))
    return [v+dt*(a1+2*b+2*c+last)/6 for v,a1,b,c,last in zip(U,k1,k2,k3,k4)]

def spectral(v):
    n=v.shape[0]
    f=t.fft.fftfreq(n,1/n);f[n//2]=0.
    return t.fft.ifft(1j*f.reshape([n]+[1]*(v.ndim-1))*t.fft.fft(v,dim=0),dim=0).real

def sup0(z):return float(z.detach().abs().max())

def constraints(U,a,sign=-1,gradmatter=True):
    E,K,phi,p=U
    gauss=cross(K,E).sum(-2)
    H=field(U,a,sign,gradmatter)
    trace=(K*E).sum((-1,-2))
    V=-(K*spectral(E)).sum((-1,-2))+spectral(trace)+p*spectral(phi)
    D0=-spectral((K*E[...,0:1,:]).sum(-1))
    D0[...,0]+=V
    return [sup0(H),sup0(D0),sup0(gauss),float((H*lapse(U)).mean())]

def observable(U):
    g,v=view(U)
    return [t.linalg.det(g[...,1:,1:]).sqrt(),.5*(g[...,1,1]/g[...,2,2]).log(),v]
