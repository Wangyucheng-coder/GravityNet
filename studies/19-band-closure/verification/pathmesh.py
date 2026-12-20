"""Single finite-stencil model. Geometry is built out of local axes and tags.
Real-space convolutions use the periodized kernel of the finite Laurent polynomial.
"""
from stencil import symbols,table
from corner import *
import gc
def mx(x):return float(x.detach().abs().max())
def linear(f,i,m):
    x=f.movedim(i,0)
    return (m@x.reshape(x.shape[0],-1)).reshape(x.shape).movedim(0,i)
class Mesh:
    def __init__(self,n,w,collapse=False,rotation=False):
        self.n=n;self.a=2*math.pi/n;self.w=w
        self.rotation=rotation
        self.D={};self.A={};self.Z={}
        theta=np.fft.fftfreq(n)*2*math.pi
        if w>0:
            d,A,h,_=symbols(theta,n,w)
        else:
            d=2*np.sin(.5*theta)/self.a
            A=np.cos(.5*theta);h=1j*np.sin(.5*theta)
        idx=np.arange(n)
        def matrix(U):
            z=np.fft.ifft(U)
            assert peak(z.imag)<1e-11
            return t.tensor(z.real[(idx[:,None]-idx[None,:])%n])
        for x0 in (0,1):
            phase=np.exp((.5-x0)*1j*theta)
            self.D[x0]=matrix(1j*d*phase)
            self.A[x0]=matrix(A*phase)
        self.H=matrix(h*np.exp(-.5j*theta))
        if collapse:self.H*=0
        self.L=[t.stack([self.A[1]+(1-2*int(bool(v&b(i))))*self.H for v in range(8)])
                for i in range(3)]
    def diff(self,f,p,i):return linear(f,i,self.D[int(bool(p&b(i)))])
    def sample(self,f,p,s=0):
        for i in range(3):
            if (p^s)&b(i):f=linear(f,i,self.A[int(bool(p&b(i)))])
        return f
    def align(self,f,p):
        z=f.unsqueeze(0).expand((8,)+f.shape)
        for i in range(3):
            if not p&b(i):continue
            x=z.movedim(i+1,1)
            z=t.bmm(self.L[i],x.reshape(8,self.n,-1)).reshape(x.shape).movedim(1,i+1)
        return z
    def gather(self,Y,tag=0):
        return tensor9(lambda i,j:self.align(Y[...,i,j],tag^pos(i,j)))
    def collocate(self,Y,tag=0,S=0):
        return tensor9(lambda i,j:self.sample(Y[...,i,j],tag^pos(i,j),S))
    def connection(self,g):
        ev={s:frame(self.collocate(g,0,s)) for s in (0,3,5,6)}
        e=tensor9(lambda i,j:ev[pos(i,j)][...,i,j])
        def curl(j,k):
            m,n=(k+1)%3,(k+2)%3
            return self.diff(e[...,j,m],pos(j,m),n)-self.diff(e[...,j,n],pos(j,n),m)
        B=tensor9(curl)
        def solve(s):
            f=self.collocate(e,0,s);u=self.collocate(B,7,s)
            X=(u@T(f))/det(f)[...,None,None]
            return (.5*X.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None]*I-T(X))@f
        G={s:solve(s) for s in (1,2,4,7)}
        gam=tensor9(lambda i,j:G[7^pos(i,j)][...,j,i])
        def deriv(k,m):
            i,j=(k+1)%3,(k+2)%3
            return self.diff(gam[...,j,m],7^pos(j,m),i)-self.diff(gam[...,i,m],7^pos(i,m),j)
        return gam,tensor9(deriv)
    def density(self,g,p,q,u,sgn=-1):
        gam,F=self.connection(g)
        f=self.gather(g);e=frame(f);v=det(e)
        z=self.gather(p)
        K=(2*f@z-(f*z).sum((-2,-1))[...,None,None]*I)@T(e)/v[...,None,None]
        G=self.gather(gam,7)
        def turn(X,Y):
            x=X.roll(-1,-2);y=Y.roll(1,-2)
            return star(x,y,self.a) if self.rotation else cross(x,y)
        X=G+K;Y=G-K
        rot=.5*(turn(X,Y)+turn(Y,X)) if sgn==-1 else .5*(turn(X,X)+turn(Y,Y))
        geom=((rot+self.gather(F))*T(e)).sum((-2,-1))
        dq=v3(*(self.align(self.diff(q,0,i),b(i)) for i in range(3)))
        grad=(invT(e)@dq[...,None]).squeeze(-1)
        # V(q) = 0.49 q^2/2 + 0.4 q^4/4
        matter=.5*(u*u/v+v*((grad*grad).sum(-1)+.49*q*q+.2*q**4))
        return (geom+matter).mean(0)
    def momentum(self,g,p,q,u,X):
        # Pointwise canonical Lie derivative with true positions for each factor.
        f=self.gather(g);z=self.gather(p)
        expr=0.
        for k in range(3):
            V=self.align(X[...,k],b(k))
            dg=tensor9(lambda i,j:self.align(self.diff(g[...,i,j],pos(i,j),k),pos(i,j)^b(k)))
            expr=expr+V*((z*dg).sum((-2,-1))+u*self.align(self.diff(q,0,k),b(k)))
        B=tensor9(lambda k,j:self.align(self.diff(X[...,k],b(k),j),pos(k,j)))
        return (expr+2*((f@z)*B).sum((-2,-1))).mean()
    def place_vector(self,f):
        return v3(*(self.sample(f[...,i],b(i)) for i in range(3)))
    def slope(self,f):
        return v3(*(self.sample(self.diff(f,0,i),b(i)) for i in range(3)))
    def carry(self,X):
        return v3(*(self.sample(X[...,i],0,b(i)) for i in range(3)))
    def target(self,g,N,M,X,Y):
        x,y=self.place_vector(X),self.place_vector(Y)
        def act(u,v):return (u*self.slope(v)).sum(-1)
        c=self.carry(v3(*(act(x,y[...,i])-act(y,x[...,i]) for i in range(3))))
        W=N[...,None]*self.slope(M)-M[...,None]*self.slope(N)
        vel=(T(invT(self.collocate(g)))@W[...,None]).squeeze(-1)
        return self.carry(vel),act(x,N),c
def data(n,harmonic=1,seed=9213):
    x=2*math.pi*t.arange(n)/n
    L=t.stack(t.meshgrid(x,x,x,indexing='ij'),-1)
    rng=np.random.default_rng(seed)
    freq=np.array([j for j in itertools.product((-1,0,1),repeat=3) if j>(0,0,0)])*harmonic
    w=t.tensor(freq,dtype=t.float64)
    def source(p,scale=1):
        off=t.tensor([float(bool(p&b(i))) for i in range(3)])*math.pi/n
        phase=(L+off)@w.T
        a1,a2=t.tensor(rng.normal(size=(2,len(w))))
        return scale*((t.sin(phase)*a1+t.cos(phase)*a2).sum(-1)/math.sqrt(len(w)))
    def mat(scale):
        J=tensor9(lambda i,j:source(pos(i,j),scale))
        return .5*(J+T(J))
    H=mat(.23);p=mat(.46);q=source(0,.48);u=source(0,.4)
    N=source(0)+1;M=source(0)-.35
    X,Y=(v3(*(source(b(i),.62) for i in range(3))) for j in range(2))
    return H,p,q,u,N,M,X,Y
