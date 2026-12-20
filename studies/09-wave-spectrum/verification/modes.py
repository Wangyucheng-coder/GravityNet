"""Fourier Hessians derived from unsmoothed link averages.
Direct differentiation of the matrix-valued loop is an independent check.
"""
from filtering import original_density
from link_core import *
from scipy.linalg import eigvals,norm
from itertools import product
axes=np.eye(3)
B=np.array([np.diag(w) for w in axes]+[(np.outer(axes[i],axes[j])+np.outer(axes[j],axes[i]))/math.sqrt(2)
                                      for i,j in [(1,2),(2,0),(0,1)]])
def pair(x):return np.einsum('aij,ij->a',B,x)
def full(q):return np.einsum('a,aij->ij',q,B)

def terms(theta,x):
    h=full(x);k=2*h-np.trace(h)*np.eye(3)
    d=np.sin(theta);l=np.cos(theta*.5)**2
    w=np.cross(d,h)*.5
    T=V=C=0.
    for m in range(3):
        i,j=(m+1)%3,(m+2)%3
        f=-d[i]*l[j]*w[j]+d[j]*l[i]*w[i]
        C+=f[m]
        V+=.5*np.dot(h[m],f)+l[i]*l[j]*(w[i,i]*w[j,j]-w[i,j]*w[j,i])
        T-=l[i]*l[j]*(k[i,i]*k[j,j]-k[i,j]*k[j,i])
    return np.array([T,V,C])
def symbol(theta):
    p=np.eye(6)
    one=np.array([terms(theta,i) for i in p])
    both=np.array([[terms(theta,i+j) for i in p] for j in p])
    H=both-one[:,None,:]-one[None,:,:]
    C=one[:,2]
    D=2*np.stack([e@np.sin(theta) for e in B],1)
    return H[:,:,0],H[:,:,1],C,D
def direct(theta,x,y,n=8):
    k=t.tensor(theta)
    u=t.stack(t.meshgrid(*([t.arange(n)]*3),indexing='ij'),-1)
    wave=t.cos(u.double()@k)
    factor=(wave*wave).sum()
    a=t.zeros(6,requires_grad=True);b=t.zeros(6,requires_grad=True)
    w=wave[...,None,None]
    def h(s):return t.einsum('i,ijk->jk',s,t.tensor(B))*w
    raw=original_density(h(a),h(b),False)
    lin=t.autograd.grad((raw*wave).sum()/factor,a,retain_graph=True)[0]
    g=t.autograd.grad(raw.sum()/factor,(a,b),create_graph=True)
    r,s=t.autograd.grad(g[0]@t.tensor(x)+g[1]@t.tensor(y),(a,b))
    return r.numpy(),s.numpy(),lin.numpy()
def inspect(theta,check=False):
    T,V,C,D=symbol(theta)
    vals=np.linalg.eigvals(T@V)
    w=sorted(vals,key=lambda x:(x.real,x.imag))
    # Continuum shift and scalar generators with the same centered momentum.
    P=np.eye(6)-D.T@np.linalg.pinv(D@D.T)@D
    anomaly=[norm(C@D.T),norm(D@V,2),norm(C@T@P)]
    a=dict(thetapi=(theta/np.pi).tolist(),scalar=float(sum(np.sin(theta)**2)),
           eig=[[float(x.real),float(x.imag)] for x in w],constraint=list(map(float,anomaly)))
    if check:
        gen=np.random.default_rng(857)
        x,y=gen.normal(size=(2,6))
        hv,ht,c=direct(theta,x,y)
        a['test']=[float(norm(hv-V@x)),float(norm(ht-T@y)),float(norm(c-C))]
        print("DIRECT",a['test'],flush=True)
        assert max(a['test'])<1.e-9
    return a
def run():
    out=[]
    for th in [(1,0,0),(1,1,0),(1,1,1),(1,2,3),(1,2,0),(2,3,3),(2,2,0)]:
        q=inspect(np.array(th)*np.pi/4,True)
        print('SPEC',th,*['%.6g%+.2gi'%tuple(v) for v in q['eig']],flush=True)
        out.append(q)
    # Avoid pretending that a numerical eigenvalue near zero is an extra particle.
    sweep=[]
    for d in ([1,0,0],[1,1,0],[1,1,1],[1,2,3]):
        a=np.array(d)/norm(d);v=[]
        for h in (1.,.5,.25,.125,.0625,.03125):
            z=inspect(a*h)
            y=np.array(z['eig'])
            v.append([h,*((h*h-y[-2:,0])/h**4).tolist(),float(np.max(abs(y[:,1]))),float(y[0,0])])
        sweep.append(v)
    return dict(direct=out,series=sweep,
     constraint_labels=['C_shift','D_potential','C_rate_on_divergence_free'],
     small_columns=['ka','B4_1','B4_2','imag','min_real'],torch=str(t.__version__))
if __name__=='__main__':
    if Path('modes.json').exists():raise FileExistsError("fresh directory")
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('MODES',os.getpid(),flush=True)
    save('modes',run(),('link_core.py','filtering.py'))
