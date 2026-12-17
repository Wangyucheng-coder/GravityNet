"""Two distinct LVK one-parameter reanalyses. The A0 route is primary.
Never multiply the mg and A0 results together. Numbers in the grids use peV units.
"""
from dispersion import *
def bound(data,x,power):
    z=x**power
    l=logs(data,z)
    def stat(a):
        c=cumulative(x,a)
        return [quant(x,c,.5),quant(x,c,.9),float(x[np.argmax(a)]),
                float(max(a)-a[0]),float(a[-1]-max(a))]
    L=l.sum(axis=0)
    main=stat(L)
    alt=[]
    for n,q,p,_ in data:
        # Independent positive interpolation, clipped only on a log scale.
        i0=max(0,int(np.searchsorted(q,0.))-4)
        i1=min(len(q),int(np.searchsorted(q,z[-1]))+6)
        g=PchipInterpolator(q[i0:i1],np.log(np.maximum(p[i0:i1],1e-220)))
        alt.append(g(z[::2]))
    p2=np.sum(alt,axis=0)
    q2=quant(x[::2],cumulative(x[::2],p2),.90)
    other=[(quant(x,cumulative(x,L-v),.9),data[i][0]) for i,v in enumerate(l)]
    return dict(primary=main,old=stat(l[:43].sum(axis=0)),pchip=q2,
                loo90=[min(other),max(other)],
                norm=[min(k[3] for k in data),max(k[3] for k in data)])
def main():
    print("BEGIN_MASS",os.getpid(),flush=True)
    # Variables in units 1e-23 eV/c^2 for mass, and 1e-46 eV^2 for A0.
    A=inputs('a0',1e22); B=inputs('mg',1e11)
    assert [i[0] for i in A]==[i[0] for i in B]
    boundmax=min(min(math.sqrt(i[1][-1]) for i in A),min(i[1][-1] for i in B))
    xmax=min(.997*boundmax,15.)
    x=np.linspace(0,xmax,30001)
    primary=bound(A,x,2); see=bound(B,x,1)
    print("LIMITS",primary["primary"],see["primary"],flush=True)
    # Check signed A0 against Table 5 before any nonlinear transformation.
    lo=max(i[1][0] for i in A); hi=min(i[1][-1] for i in A)
    z=np.linspace(.999*max(lo,-100.),.999*min(hi,100.),20001)
    l=logs(A,z).sum(axis=0)
    signed=summary(z/10,l)
    print("A0_SIGNED",signed,flush=True)
    assert abs(signed[0]+.96)<.04 and abs(signed[2]-.42)<.04
    assert abs(primary["primary"][1]-1.92)<.035
    assert primary['primary'][-1]<-12 and see['primary'][-1]<-12
    assert abs(primary['pchip']-primary["primary"][1])<.01
    assert abs(see['pchip']-see["primary"][1])<.01
    raw=logs(A,x*x).sum(axis=0)
    cf=logs(B,x).sum(axis=0)
    chart=[[float(round(k,3)),float(round(math.exp(np.interp(k,x,raw)-max(raw)),7)),
            float(round(math.exp(np.interp(k,x,cf)-max(cf)),7))] for k in np.arange(0,4.01,.08)]
    d=dict(files={n:sha(n) for n in ("mass.py","lvk.py","dispersion.py","manifest_mg.json","manifest_a0.json")},
           columns=["median","90th","mode","dlnL_over_zero","log_tail"],
           signed_A0_in_1em45=signed,grid_limit=xmax,units="1e-23 eV/c^2",
           A0_mass_prior=primary,direct_mg_prior=see,events=len(A),
           chart=[["m","primary","alternate"]]+chart)
    write_result("mass",d)
if __name__=="__main__":main()
