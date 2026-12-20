"""Full finite-stencil nonlinear matter evolution on all 40^3 modes, including high harmonics.
The tensor response is read from the (unfiltered) stress of the paired spatial sampler.
"""
from pathmesh import *
from scipy.fft import fftn,ifftn
from itertools import product
mom=np.array([[-3,-2,0,-2],[-3,2,0,2],[2,1,1,-1],[2,-1,-1,-1]],int)
polar=np.array([[[1,0,0],[0,-1,0],[0,0,0]],[[0,1,0],[1,0,0],[0,0,0]]])/math.sqrt(2.)
q=np.array([0,0,2])
def transfer(n,w):
    theta=2*math.pi*np.fft.fftfreq(n);a=2*math.pi/n
    if w>0:d,A,_,_=symbols(theta,n,w)
    else:d=2*np.sin(theta/2)/a;A=np.cos(theta/2)
    k=np.indices((n,n,n)).reshape(3,-1)
    dest=np.ravel_multi_index(tuple((-k-q[:,None])%n),(n,n,n))
    x,y,z=d[k]
    plus=(x*x-y*y)/math.sqrt(2.)
    cross=math.sqrt(2.)*(x*A[k[0]])*(y*A[k[1]])
    return np.sqrt(1+x*x+y*y+z*z),dest,np.stack([plus,cross])
def compare(n,w):
    # Use the actual angle energy and a mass/potential adjustment at every corner.
    m=Mesh(n,w)
    t.manual_seed(528)
    field=t.randn(n,n,n)
    P=t.zeros(n,n,n,3,3)
    G=P.clone().requires_grad_(True)
    g=I+.5*(G+T(G))
    H=m.density(g,P,field,0*field)+det(m.gather(g)).sqrt().mean(0)*(
             .255*field**2+(.002/24-.1)*field**4)
    dg=t.autograd.grad(H.sum(),G)[0]
    stress=-2*t.einsum('pij,xyzij->pxyz',t.tensor(polar),dg).detach().numpy()
    ref=np.fft.fftn(stress,axes=(1,2,3),norm='forward')[:,0,0,-2]
    _,other,TT=transfer(n,w)
    f=np.fft.fftn(field,norm='forward').flatten()
    return peak(ref-TT@(f*f[other]))
def target(T):
    ans=np.zeros(2,complex)
    J=lambda x:np.sinc(x*T/(2*math.pi))*np.exp(-.5j*x*T)
    for sign in product((-1,1),repeat=4):
        L=np.array(sign)[:,None]*mom
        total=L.sum(0)
        if not (total[1:]==-q).all():continue
        for r in L:
            s=total-r
            w=math.sqrt(1+s[1:]@s[1:]);sig=s[0]
            weight=(-J(total[0]+2)+.5*(1+sig/w)*J(r[0]+w+2)+.5*(1-sig/w)*J(r[0]-w+2))/(w*w-sig**2)
            ans-=2*weight*np.einsum('i,pij,j->p',r[1:],polar,s[1:])
    return ans
def run(n,w,T,steps,lam):
    if time.perf_counter()-t0>460:raise TimeoutError()
    freq,dest,tt=transfer(n,w)
    signs=np.array([[1,1,1,1],[1,-1,1,1]])
    z=np.zeros((2,n**3),complex);p=z.copy()
    for j,x in enumerate(mom):
        for s in (-1,1):
            i=np.ravel_multi_index(tuple((s*x[1:])%n),(n,n,n))
            z[:,i]+=signs[:,j]
            p[:,i]+=-1j*x[0]*s*signs[:,j]
    def source(z):
        a=z*z[:,dest]
        return .5*(tt@(a[0]-a[1]))
    def force(z):
        field=ifftn(z.reshape(2,n,n,n),axes=(1,2,3),norm='forward',workers=1)
        assert peak(field.imag)<1e-9
        f=field.real
        return -lam*fftn(f*f*f,axes=(1,2,3),norm='forward',workers=1).reshape(2,n**3)/6
    dt=T/steps
    c=np.cos(freq*dt);s=np.sin(freq*dt)
    f=force(z)
    sum0=source(z)
    for i in range(1,steps+1):
        p+=.5*dt*f
        z,p=c*z+s*p/freq,c*p-s*freq*z
        f=force(z)
        p+=.5*dt*f
        sum0+=(1 if i==steps else 2+2*(i%2))*np.exp(-2j*i*dt)*source(z)
    return sum0/(3*steps*lam)
def study(w,steps):
    T=8.;ref=target(T);old=None
    data=[]
    for n in steps:
        v=[run(40,w,T,n,g) for g in (.004,.002,.001)]
        z=(4*(2*v[2]-v[1])-(2*v[1]-v[0]))/3
        est=None if old is None else peak((4*z-old)/3-ref)
        data.append([n,[peak(x-ref) for x in v],z.real.tolist(),z.imag.tolist(),peak(z-ref),est])
        old=z
        print('JW',w,n,peak(z-ref),est,flush=True)
    return [w,data]
if __name__=='__main__':
    if Path('jointwave.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('JOINTWAVE',os.getpid(),flush=True)
    a=compare(12,2)
    print('METRIC',a,flush=True)
    assert a<1.e-9
    series=[study(0,(128,256)),study(2,(128,256)),study(4,(64,128,256,512))]
    save('jointwave',dict(grid=40,time=8,mass=1.,lambdas=[.004,.002,.001],metric_error=a,
       series=series,columns=['steps','single_errors','real','imag','coupling_error','time_error'],
       torch=str(t.__version__)),('stencil.py','pathmesh.py','corner.py','link_core.py'))
