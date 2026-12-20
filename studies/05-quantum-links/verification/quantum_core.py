"""A finite flux chart and oriented quantum loops on small periodic strips.
The coframe is diagonal. Only listed (site, direction) pairs can change.
Units hbar=kappa=a=1. No classical continuum energy is used in this file.
"""
from fd import *
from scipy import sparse
from scipy.linalg import polar, eigh, expm, norm, svdvals
from scipy.sparse.linalg import expm_multiply
from functools import reduce
import itertools
k=np.kron
def tensor(seq):return reduce(k,seq)
def adj(a):return a.conj().T
def herm(a):return (a+adj(a))/2.
def skew(i):return np.cross(np.eye(3)[i],np.eye(3)).T
def cyclic(j):return (j+1)%3,(j+2)%3
def depmatrix(M):
    # SO(3)-valued functions of the simultaneous commuting flux coordinates.
    return np.block([[np.diag(M[:,i,j]) for j in range(3)] for i in range(3)])
def neutral(e):
    # e[x,q,i] is the length of local axis i at configuration q.
    g=e**2
    der=np.zeros((*g.shape,3))
    der[...,0]=(np.roll(g,-1,0)-np.roll(g,1,0))/2
    def antis(x,i):
        D=np.zeros((len(e[x]),3,3))
        D[:,i,:]=der[x,:,i,:]
        return D-D.transpose(0,2,1)
    links={}
    for x,i in itertools.product(range(len(e)),range(3)):
        y=(x+int(i==0))%len(e)
        m=.5*(g[x]+g[y])[:,:,None]*np.eye(3)+.25*(antis(x,i)+antis(y,i))
        m=m/e[x][:,:,None]/e[y][:,None,:]
        links[x,i]=depmatrix(np.array([polar(a)[0] for a in m]))
    return links

class Strip:
    def __init__(self,centers,moves,d=3):
        assert d%2 and len({q[:2] for q in moves})==len(moves)
        self.n=n=len(centers);self.D=D=d**len(moves)
        self.id=np.eye(D);self.eye=np.eye(3*D)
        coords=np.array(list(itertools.product(range(d),repeat=len(moves))))-d//2
        E=np.broadcast_to(np.asarray(centers,float)[:,None,:],(n,D,3)).copy()
        R={}
        for j,(x,i,delta) in enumerate(moves):
            E[x,:,i]+=coords[:,j]*delta
            V=1j*(np.eye(d,k=1)-np.eye(d,k=-1))/(2*delta)
            K=tensor([V if q==j else np.eye(d) for q in range(len(moves))])
            # Finite unitary Cayley factor for a half-link.
            A=k(skew(i),K)/4.
            R[x,i]=np.linalg.solve(self.eye-A,self.eye+A)
        assert E.min()>0
        self.v=np.sqrt(E.prod(-1))
        self.e=self.v[...,None]/E
        self.C=E**2/self.v[...,None]
        self.U={}
        U0=neutral(self.e)
        self.unit=0.
        for (x,i),M in U0.items():
            y=self.go(x,i,1)
            for s in [-1,1]:
                P=R.get((x,i),self.eye)
                Q=R.get((y,i),self.eye)
                if s<0:P=adj(P);Q=adj(Q)
                W=P@M@Q
                self.U[x,i,s]=W
                self.unit=max(self.unit,float(norm(adj(W)@W-self.eye)))
        assert self.unit<1.e-10
    def go(self,x,i,step):
        return (x+step*int(i==0))%self.n
    def transport(self,x,i,s,u):
        return self.U[x,i,s] if u==1 else adj(self.U[self.go(x,i,-1),i,s])
    def face(self,x,i,j,s,t):
        F=0.
        for a,b in itertools.product((-1,1),repeat=2):
            P=self.transport(x,i,s,a)@self.transport(self.go(x,i,a),j,t,b)
            Q=self.transport(x,j,t,b)@self.transport(self.go(x,j,b),i,s,a)
            W=(P@adj(Q)).reshape(3,self.D,3,self.D)
            F=F+(a*b/8.)*(W[j,:,i,:]-W[i,:,j,:])
        return F
    def action(self,x,s,t):
        return herm(sum(self.e[x,:,j,None]*self.face(x,*cyclic(j),s,t) for j in range(3)))
    def sectors(self,x):
        a=self.action(x,1,-1);b=self.action(x,-1,1)
        c=self.action(x,1,1);d=self.action(x,-1,-1)
        return (a+b)/2.,(c+d)/2.,float(norm(a-b,2)/2)
    def scalar(self,x,p2):return np.diag(p2/(2*self.v[x]))
    def wave(self,x,H):
        r=np.sqrt(self.v[x])
        return -2*(r[:,None]*H*r[None,:])
def one(d=3):
    return Strip([[1.31,1.49,1.65]],[(0,0,.32),(0,1,.27),(0,2,.37)],d)
def chain(d=3):
    return Strip([[1.31,1.49,1.65],[1.27,1.15,1.38],[1.19,1.23,1.13]],
                 [(0,0,.32),(1,1,.27),(2,2,.37)],d)
