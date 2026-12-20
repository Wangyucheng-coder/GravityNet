"""Evolve staggered metric variables. No loop-scheme trajectory or future values enter a stage."""
from corner import *
import wave_reference as ref
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import gc

def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def start(z):
    E,K,f,u=[t.tensor(x[:,None,None]) for x in ref.setup(z)]
    v=volume(E)
    e=v[...,None,None]*T(invT(E))
    g=T(e)@e;inv=t.linalg.inv(g)
    L=K@e
    p=.5*v[...,None,None]*(inv@L@inv-tr(inv@L)[...,None,None]*inv)
    return [g,(p+T(p))/2,f,u]
def evolve(y,rho,a,dt):
    def rhs(u):
        z=[x.detach().requires_grad_(True) for x in u]
        h,m,f,q=z
        g=(h+T(h))/2;p=(m+T(m))/2
        N=rho*g[...,0,0].sqrt()
        H=density(g,p,f,q,a)
        assert 0.<float(N.detach().min()) and float(N.detach().max())<2.
        V,W,U,R=t.autograd.grad((N*H).sum(),z)
        return [W,-V,R,-U]
    def inc(v,w):return [x+dt*w*j for x,j in zip(y,v)]
    A=rhs(y);B=rhs(inc(A,.5));C=rhs(inc(B,.5));D=rhs(inc(C,1))
    return [x+dt*(a1+2*b1+2*c1+d1)/6 for x,a1,b1,c1,d1 in zip(y,A,B,C,D)]
def diff(x):
    n=len(x);k=np.fft.fftfreq(n,1/n)
    return np.fft.ifft(1j*k*np.fft.fft(x)).real
def sliceobs(rows):
    rows=np.array(rows)
    vals=[];ts=[]
    assert np.min(np.diff(rows[:,:,0],axis=0))>0.
    for j in range(rows.shape[1]):
        S=CubicSpline(np.linspace(1.,2.,len(rows)),rows[:,j,:])
        root=brentq(lambda u:S(u)[0]-ref.clock,1.,2.)
        vals.append(S(root));ts.append(root)
    f,v,A,P,Q,w=np.array(vals).T
    tilt=w*diff(ts)**2
    assert tilt.max()<1.
    return np.array([A,P,Q,v*np.sqrt(1.-tilt)]),float(tilt.max())
def stats(A,P,Q,v):
    def avg(z):return float((v*z).mean()/v.mean())
    return np.array([float(v.mean()),avg(A),avg(P),math.sqrt(avg(Q*Q)),avg(A*P)])
def diagnostics(U,rho,a):
    g,p,phi,u=U
    h=density(g,p,phi,u,a)
    return [float(abs(h).max()),float((h*rho*g[...,0,0].sqrt()).mean())]
def run(n,steps,alpha,bench):
    z=np.arange(n)*2*math.pi/n
    rho=t.tensor(1+alpha*np.sin(z+.3))[:,None,None]
    a=2*math.pi/n
    y=start(z);rows=[];margin=1.e3
    initial=diagnostics(y,rho,a)
    for j in range(steps+1):
        g,p,phi,u=y
        v=det(g).sqrt()
        A=t.linalg.det(g[...,1:,1:]).sqrt()
        P=t.log(g[...,1,1]/A);Q=g[...,1,2]/g[...,1,1]
        ii=t.linalg.inv(g)[...,0,0]
        scale=ii*g[...,0,0]*rho*rho
        # Only x-y mixed entries lie on half-grids here. They have no dependence
        # on x or y. All z-transverse entries vanish by symmetry in this sector.
        assert float(abs(g[...,0,1:]).max())<1.e-9
        m=(u/v)**2-ii*t.tensor(diff(phi[:,0,0].numpy())[:,None,None])**2
        margin=min(margin,float(m.min()))
        rows.append(t.stack([phi,v,A,P,Q,scale],-1)[:,0,0].numpy())
        if j<steps:y=evolve(y,rho,a,1/steps)
    assert margin>0
    s,tilt=sliceobs(rows);o=stats(*s)
    aim=stats(*bench['slice'])
    end=diagnostics(y,rho,a)
    out=dict(n=n,steps=steps,alpha=alpha,first=initial,last=end,margin=margin,
             slice=o.tolist(),reading_err=float(abs(o-aim).max()),tilt=tilt)
    if alpha==0.:
        K=(2*g@p@g-tr(g@p)[...,None,None]*g)/v[...,None,None]
        jump=len(bench['final'][0])//n
        out['terminal']=[float(abs(x[:,0,0].numpy()-a0[::jump]).max()) for x,a0 in zip((g,K,phi,u),bench['final'])]
        out['levels']=abs(s-bench['slice'][:,::jump]).max(axis=1).tolist()
    print('CORN',n,steps,alpha,'%.5g %.5g %.5g'%(end[0],out['reading_err'],max(out.get('terminal',[0]))),flush=True)
    return out,y
def main():
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    print('STARTCORN',os.getpid(),flush=True)
    F=ref.integrate(256,512)
    rows=[]
    for n in (16,32,64,128):
        A,Y=run(n,n,0.,F)
        if n==32:old=Y
        B,Z=run(n,n,.16,F)
        rows.append(dict(n=n,first=A,second=B,difference=max(abs(x-y) for x,y in zip(A['slice'],B['slice']))))
        gc.collect()
    half,Y=run(32,64,0.,F)
    diff=max(float(abs(x-y).max()) for x,y in zip(old,Y))
    save('cornergowdy',dict(rows=rows,half=half,stepcheck=diff,reference=stats(*F['slice']).tolist(),
        fields=['g','K_cov','phi','p'],levels=['area','P','Q','volume_density'],
        slice_fields=['volume','avg_area','avg_P','rms_Q','avg_areaP'],torch=str(t.__version__)),
        ('link_core.py','corner.py','wave_reference.py'))
if __name__=='__main__':
    if Path('cornergowdy.json').exists():raise FileExistsError('New folder required')
    main()
