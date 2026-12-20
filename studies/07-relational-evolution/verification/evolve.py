"""Analytic Einstein-scalar wave used only at initialization and for scoring.
All RK4 stages are in evolution_core.step, which has no time argument.
"""
from evolution_core import *
from scipy.special import j0,j1
r=.6
A=.67
def target(z,u):
    # Symmetry orbit coordinates x,y and inhomogeneous coordinate z.
    a,b=A*j0(u),A*j1(u)
    P=a*t.cos(z);Pt=-b*t.cos(z)
    la=.5*u*u*(a*a+b*b)-u*a*b*t.cos(z)**2+2*r*r*math.log(u)
    lat=u*(a*a*t.sin(z)**2+b*b*t.cos(z)**2)+2*r*r/u
    n=t.exp(la/4)/u**.25
    e=v3(n,math.sqrt(u)*t.exp(P/2),math.sqrt(u)*t.exp(-P/2))
    E=t.diag_embed((u*n)[...,None]/e)
    K=t.diag_embed(e*v3(lat/4-.25/u,.5/u+.5*Pt,.5/u-.5*Pt)/n[...,None])
    return [E,K,z*0+r*math.log(u),z*0+r]
def run(n,steps,sign=-1,gradmatter=True,feedback=True):
    z=(2*math.pi/n)*t.arange(n)[:,None,None]
    a=2*math.pi/n;dt=1/steps
    U=target(z,1.)
    base=constraints(U,a,sign,gradmatter)
    clock=r*math.log(1.75)
    minrate=100.
    found=t.zeros_like(z,dtype=t.bool)
    old=observable(U)
    clkA=t.zeros_like(z);clkP=t.zeros_like(z)
    samples=[]
    for j in range(steps):
        V=step(U,a,dt,sign,gradmatter,feedback)
        P=observable(V)
        minrate=min(minrate,float(((V[2]-U[2])/dt).min()))
        take=(U[2]<=clock)&(V[2]>=clock)&(~found)
        w=(clock-U[2])/(V[2]-U[2])
        for k,out in enumerate((clkA,clkP)):
            out[take]=(old[k]+w*(P[k]-old[k]))[take]
        found|=take
        U=V;old=P
        if (j+1)%(steps//4)==0:
            samples.append([float((j+1)*dt+1),float(U[2].mean()),float(P[0].mean()),
                            float(P[1][0,0,0]),float(P[2].mean()),sup0(field(U,a,sign,gradmatter))])
    end=constraints(U,a,sign,gradmatter)
    desired=target(z,2.)
    errs=[sup0(u-v) for u,v in zip(U,desired)]
    at_clock=None
    if bool(found.all()):
        Z=observable(target(z,1.75))
        at_clock=[sup0(clkA-Z[0]),sup0(clkP-Z[1]),float(clkA.mean()),float(clkP[0,0,0])]
    print('EVO',n,steps,sign,int(gradmatter),int(feedback),
            '%.5g %.5g %.5g %.5g'%(max(errs),end[0],end[1],minrate),flush=True)
    assert all(bool(t.isfinite(w).all()) for w in U)
    return dict(n=n,steps=steps,sign=sign,gradient=gradmatter,feedback=feedback,
        error=errs,initial=base,final=end,conservation=abs(base[-1]-end[-1]),
        clock=at_clock,clock_min_slope=minrate,
        samples=samples if n==64 else []),U
def main():
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('EVOLVE',os.getpid(),t.__version__,flush=True)
    data=[];coarse=None
    for n in (8,16,32,64):
        row,U=run(n,n)
        data.append(row)
        if n==16:coarse=U
    tm,V=run(16,32)
    check=max(sup0(u-v) for u,v in zip(coarse,V))
    negatives=[]
    for options in [(-1,True,False),(-1,False,True),(1,True,True)]:
        try:negatives.append(run(16,16,*options)[0])
        except AssertionError:
            if options[0]!=1:raise
            negatives.append(dict(sign=1,gradient=True,feedback=True,status='left tested chart'))
    assert data[-1]['clock'] and data[-1]['clock_min_slope']>0
    assert max(data[-1]['error'])<max(data[-2]['error']) and data[-1]['final'][0]<data[-2]['final'][0]
    save('evolve',dict(r=r,amplitude=A,torch=str(t.__version__),
        err_labels=['E','K','phi','p'],diagnostics=['H','D','rotation','mean_generator'],
        at_phi=['area_error','P_error','mean_area','P_at_z0'],
        sample_labels=['t','mean_phi','mean_area','P_at_z0','mean_volume','H_error'],
        main=data,half_step=tm,step_difference=check,controls=negatives),('link_core.py','evolution_core.py'))
if __name__=='__main__':
    if Path('evolve.json').exists():raise FileExistsError('Use a fresh directory')
    main()
