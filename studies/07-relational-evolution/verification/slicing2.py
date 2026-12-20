"""Two lapse textures, one scalar level set, and an independent 4D residual.
No continuum equation is substituted into any time derivative of the residual.
"""
from evolution_core import *
import wave_reference as ref
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import gc

def time_d(f,h):
    return ((f[:-4]-f[4:])+8*(f[3:-1]-f[1:-3]))/(12*h)
def space_d(f,axis=1):
    n=f.shape[axis];k=2*np.pi*np.fft.fftfreq(n,2*np.pi/n)
    sh=[1]*f.ndim;sh[axis]=n
    return np.fft.ifft(1j*k.reshape(sh)*np.fft.fft(f,axis=axis),axis=axis).real
def residual(metrics,fields,dt):
    # Axes are (time sample, node, derivative, spacetime index, spacetime index).
    m=np.array(metrics);f=np.array(fields)
    assert m.shape[0]==9
    n=m.shape[1]
    d=np.zeros((5,n,4,4,4))
    d[:,:,0]=time_d(m,dt);d[:,:,1]=space_d(m[2:-2])
    low=.5*(d.transpose(0,1,3,2,4)+d.transpose(0,1,3,4,2)-d)
    inv=np.linalg.inv(m[2:-2])
    G=np.einsum('tnal,tnlij->tnaij',inv,low)
    dd=np.zeros((n,4,4,4,4))
    dd[:,0]=time_d(G,dt)[0]
    dd[:,1]=space_d(G[2],0)
    g=G[2]
    Ric=(np.einsum('naaij->nij',dd)-np.einsum('njaia->nij',dd)+
       np.einsum('naab,nbij->nij',g,g)-np.einsum('najb,nbia->nij',g,g))
    dp=np.zeros((5,n,4))
    dp[:,:,0]=time_d(f,dt);dp[:,:,1]=space_d(f[2:-2])
    volume=np.sqrt(-np.linalg.det(m[2:-2]))
    flux=volume[...,None]*np.einsum('tnij,tnj->tni',inv,dp)
    box=(time_d(flux[:,:,0],dt)[0]+space_d(flux[2,:,1],0))/volume[2]
    src=np.einsum('ni,nj->nij',dp[2],dp[2])
    return [float(abs(x).max()) for x in (Ric-src,box,Ric,src,Ric-Ric.swapaxes(-1,-2))]
def measures(A,P,Q,v):
    # Normalized per coordinate period with a fixed pair of Killing cycles.
    scale=v.mean()
    def avg(x):return float((v*x).mean()/scale)
    return [float(scale),avg(A),avg(P),math.sqrt(avg(Q*Q)),avg(A*P)]
def level(data):
    # Cubic time interpolation per column, independent spectral derivative of crossing times.
    b=np.array(data);nodes=b.shape[1];times=np.linspace(1,2,len(b))
    assert np.all(np.diff(b[:,:,0],axis=0)>0.)
    w=[];event=[]
    for j in range(nodes):
        c=CubicSpline(times,b[:,j])
        tj=brentq(lambda t:c(t)[0]-ref.clock,1.,2.)
        w.append(tj);event.append(c(tj))
    f,A,P,Q,v,k,wrongP=np.array(event).T
    tilt=k*space_d(np.array(w),0)**2
    assert tilt.max()<1.
    weight=v*np.sqrt(1-tilt)
    return measures(A,P,Q,weight),[float(min(w)),float(max(w)),float(tilt.max())],measures(A,wrongP,Q,weight)
def step_in(U,texture,h,dt):
    def f(W):
        y=[x.detach().requires_grad_(True) for x in W]
        N=lapse(y)*texture
        assert 0<float(N.detach().min()) and float(N.detach().max())<2.
        F=(N*field(y,h)).sum()
        e,k,x,p=t.autograd.grad(F,y)
        return [-k,e,p,-x]
    def move(k,r):return [a+dt*r*b for a,b in zip(U,k)]
    a=f(U);b=f(move(a,.5));c=f(move(b,.5));d=f(move(c,1))
    return [q+dt*(i+2*j+2*k+l)/6 for q,i,j,k,l in zip(U,a,b,c,d)]
def run(n,alpha):
    h=2*math.pi/n;dt=1/n
    z=h*np.arange(n)
    texture=t.tensor(1+alpha*np.sin(z+.3))[:,None,None]
    U=[t.tensor(x[:,None,None]) for x in ref.setup(z)]
    rows=[];metrics=[];fields=[];minnorm=math.inf
    for j in range(n+1):
        g,v=view(U)
        N=lapse(U)*texture
        A,wrongP,_=observable(U)
        P=t.log(g[...,1,1]/A)
        Q=g[...,1,2]/g[...,1,1]
        scale=N*N*t.linalg.inv(g)[...,0,0]
        f=U[2]
        causal=(U[3]/v)**2-t.linalg.inv(g)[...,0,0]*spectral(f)**2
        minnorm=min(minnorm,float(causal.min()))
        rows.append(t.stack([f,A,P,Q,v,scale,wrongP],-1)[:,0,0].numpy())
        if abs(j-n//2)<=4:
            m=np.zeros((n,4,4));m[:,0,0]=-N[:,0,0].numpy()**2
            m[:,1:,1:]=g[:,0,0].numpy()
            metrics.append(m)
            fields.append(f[:,0,0].numpy())
        if j<n:U=step_in(U,texture,h,dt)
    assert minnorm>0.
    obs,span,counter=level(rows)
    check=residual(metrics,fields,dt)
    return dict(alpha=alpha,slice=obs,single_polarization_formula=counter,span=span,normal_min=minnorm,ricci=check,
                coordinate_volume=float(rows[n//2][:,4].mean()))
def main():
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('SLICING2',os.getpid(),flush=True)
    exact=measures(*ref.integrate(256,512)['slice'])
    out=[]
    for n in (16,32,64,128):
        a,b=run(n,0.),run(n,.16)
        diff=max(abs(x-y) for x,y in zip(a['slice'],b['slice']))
        err=max(abs(x-y) for f in [a,b] for x,y in zip(f['slice'],exact))
        bad=max(abs(x-y) for f in [a,b] for x,y in zip(f['single_polarization_formula'],exact))
        fixed=abs(a['coordinate_volume']-b['coordinate_volume'])
        print('COMPARE',n,*['%.6g'%x for x in (diff,err,fixed,*a['ricci'][:2],*b['ricci'][:2])],flush=True)
        out.append(dict(n=n,first=a,second=b,slice_change=diff,max_error=err,wrong_error=bad,coordinate_change=fixed))
        gc.collect()
    assert out[-1]['max_error']<out[-2]['max_error']*.5 and out[-1]['wrong_error']>10*out[-1]['max_error']
    assert out[-1]['slice_change']<1.e-4
    for key in ('first','second'):
        assert out[-1][key]['ricci'][0]<out[-2][key]['ricci'][0]
    save('slicing2',dict(exact=exact,rows=out,torch=str(t.__version__),
       labels=['volume','area','P','rmsQ','areaP'],ricci=['einstein','box','vacuum','source','antisym']),
       ('link_core.py','evolution_core.py','wave_reference.py'))
if __name__=='__main__':
    if Path('slicing2.json').exists():raise FileExistsError('Use a fresh folder')
    main()
