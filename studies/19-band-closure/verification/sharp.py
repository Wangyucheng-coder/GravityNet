"""The finite-band order bound is sharp even on smooth periodic data.
Compare the complete 3D action, a real-space 150-digit convolution, and a power sum.
"""
from pathmesh import *
from stencil import mp,poly
def physical(n,b,eps):
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    x=t.arange(n)[:,None,None]*2*math.pi/n
    M=t.sin(x).expand(n,n,n);N=t.cos(x).expand(n,n,n)
    helm=Mesh(n,b)
    g=I+0*N[...,None,None];g[...,0,0]+=eps*N
    p=t.zeros_like(g);z=eps*M;u=eps*N
    a=[v.detach().requires_grad_(True) for v in (g,p,z,u)]
    g,p,z,u=a
    S=helm.density(.5*(g+T(g)),.5*(p+T(p)),z,u)
    l=t.autograd.grad((N*S).mean(),a,retain_graph=True)
    r=t.autograd.grad((M*S).mean(),a)
    left=sum((l[i]*r[i+1]-l[i+1]*r[i]).sum() for i in (0,2))*n**3
    with t.no_grad():
        y=v3(N,N,N)
        W,_,_=helm.target(g,N,M,y,y)
        right=helm.momentum(g,p,z,u,W)
    return float(left),float(right)
def exact(n,b):
    H=table(n,b)
    p,A=H[0:2]
    angles=[2*mp.pi*j/n for j in range(n)]
    C=list(map(mp.cos,angles));S=list(map(mp.sin,angles))
    def ell(j):
        y=mp.sin(mp.pi*j/n)**2
        return n/(2*mp.pi)*mp.sin(2*mp.pi*j/n)*poly(p,y)*poly(A,y)
    elltab=[ell(k if k<n//2 else k-n) for k in range(n)]
    sinu=lambda j:S[j%n]
    co=lambda j:C[j%n]
    D=[-mp.fsum(l*sinu(k*i) for k,l in enumerate(elltab))/n for i in range(n)]
    def d(f):return [mp.fsum(D[(i-j)%n]*v for j,v in enumerate(f)) for i in range(n)]
    def times(u,v):return [a*x for a,x in zip(u,v)]
    def pair(l,r):return mp.fsum(a*x for a,x in zip(l,r))/n
    def split(f):return times(C,f),times(S,f)
    def diff(f):
        U,V=split(f)
        return 2*pair(U,d(V))-pair(f,f)
    fs=[[mp.binomial(-mp.mpf('.5'),j-1)*v**j for v in C] for j in range(1,2*b)]
    uv=[split(f) for f in fs]
    dv=[d(v) for u,v in uv]
    def c(k):
        return mp.fsum(2*pair(uv[j][0],dv[k-2-j])-pair(fs[j],fs[k-2-j]) for j in range(k-1))
    small=max(abs(c(j)) for j in range(2,2*b))
    lead=(ell(b+1)-(b+1))*(mp.binomial(-mp.mpf('.5'),b-1)/2**b)**2
    assert lead<0 and max(small,abs(c(2*b)-lead))<mp.mpf('1.e-76')
    mode=[mp.exp(1j*(b+1)*v) for v in angles]
    comm=mp.fsum(mp.conj(u)*(1j*b*v+b*(b+1)*u) for u,v in zip(mode,d(mode)))/n
    assert abs(comm-b*(b+1-ell(b+1)))<mp.mpf('1.e-76')
    rows=[]
    for eps in ['.24','.12','.06','.03','.001']:
        e=mp.mpf(eps)
        X=[e*x/mp.sqrt(1+e*x) for x in C]
        ans=diff(X)
        four=[mp.fsum(v*mp.mpc(co(i*k),-sinu(i*k)) for i,v in enumerate(X))/n for k in range(n)]
        pw=mp.fsum((elltab[(j+1)%n]-1)*abs(u)**2 for j,u in enumerate(four))
        assert abs(ans-pw)<mp.mpf('1.e-90')
        rows.append([float(e),float(ans),float(ans/(e**(2*b)*lead)),float(abs(ans-pw))])
    field=None
    if (n,b) in ((12,2),(20,4)):
        gc.collect()
        u,v=physical(n,b,.24)
        field=[u,v,u-v,abs(u-v-rows[0][1])]
        assert field[-1]<1e-11
    print('SHARP',n,b,float(lead),rows[-1][2],field,flush=True)
    return dict(n=n,band=b,previous_max=float(small),order=2*b,leading=float(lead),
       leading_error=float(abs(c(2*b)-lead)),spatial_failure=float(mp.re(comm)),values=rows,full=field)
if __name__=='__main__':
    if Path('sharp.json').exists():raise FileExistsError('Use a fresh directory')
    print('SHARPSTART',os.getpid(),flush=True)
    cases=[]
    for n,b0 in ((12,2),(16,3),(20,4),(24,5),(64,6),(96,8)):
        if time.perf_counter()-t0>210:raise TimeoutError()
        cases.append(exact(n,b0))
    save('sharp',dict(cases=cases,precision=mp.mp.dps,columns=['epsilon','residual',
         'ratio_to_leading','convolution_power_discrepancy'],full_columns=['left','right',
         'difference','prediction_error'],torch=str(t.__version__),mpmath=mp.__version__),
         ('stencil.py','pathmesh.py','corner.py','link_core.py'))
