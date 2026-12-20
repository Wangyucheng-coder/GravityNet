"""Nonuniform scalar clock and two independent polarizations.
Initial conditions are the only imported fields used in the loop update.
"""
from evolution_core import *
import wave_reference as ref
import gc

def shape(U):
    E,K,phi,p=U
    g,v=view(U)
    e=v[...,None,None]*T(invT(E))
    return g,K@e,phi,p
def read(U,a):
    E,K,f,p=U
    g,v=view(U)
    R=t.linalg.det(g[...,1:,1:]).sqrt()
    P=t.log(g[...,1,1]/R)
    Q=g[...,1,2]/g[...,1,1]
    rate=lapse(U)*p/v
    # phi_(t) is the local pulse velocity for either scalar kinetic term.
    tilt2=g[...,0,0]*t.linalg.inv(g)[...,0,0]*(spectral(f)/rate)**2
    return t.stack([R,P,Q,v*t.sqrt(t.clamp(1-tilt2,min=0.)),rate,tilt2])
def run(n,k,F,gradmatter=True,feedback=True):
    assert len(F['final'][0])%n==0
    a=2*math.pi/n;dt=1/k
    z=a*np.arange(n)
    U=[t.tensor(x[:,None,None]) for x in ref.setup(z)]
    before=constraints(U,a,-1,gradmatter)
    found=t.zeros_like(U[2],dtype=t.bool)
    old=read(U,a)
    q=t.zeros_like(old)
    tilt=float(old[-1].max());vmin=float(old[-2].min())
    for j in range(k):
        V=step(U,a,dt,-1,gradmatter,feedback)
        new=read(V,a)
        tilt=max(tilt,float(new[-1].max()));vmin=min(vmin,float(new[-2].min()))
        take=(U[2]<ref.clock)&(V[2]>=ref.clock)&(~found)
        w=(ref.clock-U[2])/(V[2]-U[2])
        q=t.where(take[None,...],old+w[None,...]*(new-old),q)
        U=V;old=new;found|=take
    end=constraints(U,a,-1,gradmatter)
    stride=len(F['final'][0])//n
    err=[float(abs(u[:,0,0].numpy()-v[::stride]).max()) for u,v in zip(shape(U),F['final'])]
    assert all(bool(t.isfinite(a).all()) for a in U)
    good=bool(found.all()) and tilt<1. and vmin>0.
    s=None;vol=None;sample=None
    if good:
        vals=q[:4,:,0,0].numpy()
        s=np.max(abs(vals-F['slice'][:,::stride]),axis=1).tolist()
        vol=float(vals[-1].mean())
        if n==128:sample=vals[:,::8].tolist()
    print('CLOCK',n,k,int(gradmatter),int(feedback),int(good),
          '%.4g %.4g %.4g %.4g %.4g'%(max(err),end[0],end[1],tilt,s[0] if s else -1),flush=True)
    return dict(n=n,k=k,gradient=gradmatter,feedback=feedback,start=before,finish=end,
        errors=err,clock_errors=s,tilt_squared_max=tilt,clock_rate_min=vmin,
        clock_volume=vol,volume_error=abs(vol-float(F['slice'][-1].mean())) if good else None,
        sample=sample),U
def main():
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('RIPPLE',os.getpid(),flush=True)
    small=ref.integrate(128,256);big=ref.integrate(256,512)
    diff=max(float(abs(q-w[::2]).max()) for q,w in zip(small['final'],big['final']))
    sub=float(abs(small['slice']-big['slice'][:,::2]).max())
    print('REF',diff,sub,big['defect'],flush=True)
    assert max(diff,sub,big['defect'])<1.e-5
    rows=[]
    for n in (16,32,64,128):
        res,Y=run(n,n,big);rows.append(res)
        if n==32:coarse=Y
        gc.collect()
    half,Z=run(32,64,big)
    stepdiff=max(sup0(u-v) for u,v in zip(coarse,Z))
    controls=[run(32,32,big,False)[0],run(64,64,big,False)[0],run(32,32,big,True,False)[0]]
    assert all(w['clock_errors'] is not None for w in rows)
    assert max(rows[-1]['errors'])<max(rows[-2]['errors'])
    assert max(rows[-1]['clock_errors'])<max(rows[-2]['clock_errors'])
    save('ripple',dict(torch=str(t.__version__),clock=ref.clock,
       confidence=[diff,sub,small['defect'],big['defect']],ref_volume=float(big['slice'][-1].mean()),
       ref_sample=big['slice'][:,::16].tolist(),labels=['g','K_cov','phi','p'],
       clock_labels=['orbit_area','P','Q','volume_density'],diagnostics=['H','D','rotation','mean_generator'],
       rows=rows,half=half,stepdiff=stepdiff,controls=controls),
       ('link_core.py','evolution_core.py','wave_reference.py'))
if __name__=='__main__':
    if Path('ripple.json').exists():raise FileExistsError('Use a fresh directory')
    main()
