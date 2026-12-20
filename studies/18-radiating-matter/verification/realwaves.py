"""All active modes of the real nonlinear field; no source or four-mode truncation.
N=40 covers the full Hamiltonian. n>=25 is a dealiased integration grid.
"""
from plateau import *
from radiate import r,q,E
from scipy.fft import fftn,ifftn
from itertools import product
def real_components():
    for signs in product((-1,1),repeat=4):
        modes=np.array(signs)[:,None]*r
        if np.array_equal(modes.sum(0)[1:],-q[1:]):yield modes
def reference(T):
    # Independent multilinear coefficient: one signed copy of each input.
    avg=lambda v:np.sinc(v*T/(2*PI))*np.exp(-.5j*v*T)
    ans=np.zeros(2,complex)
    for modes in real_components():
        total=modes.sum(0)
        for m in modes:
            z=total-m
            s=z[0];w=math.sqrt(1.+z[1:]@z[1:])
            factor=-2*np.einsum('i,kij,j->k',m[1:],E,z[1:])
            amp=-avg(total[0]+q[0])+.5*(1+s/w)*avg(m[0]+w+q[0])+.5*(1-s/w)*avg(m[0]-w+q[0])
            ans+=factor*amp/(w*w-s*s)
    return ans
def solve(n,T,steps,lam,full=False):
    assert n>=25 and not steps%2
    signs=np.array([(1,)+z for z in product((-1,1),repeat=3)] if full
                   else [(1,1,1,1),(1,-1,1,1)])
    nmode=np.arange(-6,7)
    k=np.array(list(product(nmode,repeat=3)))
    # Modes outside [-6,6]^3 have no interaction and start identically zero.
    I=np.ravel_multi_index(tuple((k%n).T),(n,n,n))
    F=np.prod(masks(k*(2*PI/40))[2],axis=1)
    w=np.sqrt(1+(k*k).sum(1))
    z=np.zeros((len(signs),len(k)),complex)
    p=z.copy()
    for j,m in enumerate(r):
        for s in (-1,1):
            loc=np.where((k==m[1:]*s).all(1))[0][0]
            z[:,loc]+=signs[:,j];p[:,loc]+=-1j*m[0]*s*signs[:,j]
    def force(z):
        have=np.zeros((len(signs),n**3),complex)
        have[:,I]=z*F
        phi=ifftn(have.reshape(-1,n,n,n),axes=(1,2,3),norm='forward',workers=1)
        assert peak(phi.imag)<1.e-10
        u=phi.real**3
        c=fftn(u,axes=(1,2,3),norm='forward',workers=1).reshape(len(signs),-1)
        return -lam*F*c[:,I]/6,(phi.real*u).mean((1,2,3))*lam/24
    def energy(z,p,pot):
        return .5*((w*abs(z))**2+abs(p)**2).sum(1)+pot
    # Low-band gradient stress; the order-lambda paths in the selected channel
    # all lie in the flat part of the filter.
    sel=np.where((np.abs(k)<=4).all(1)&(np.abs(k+q[1:])<=4).all(1))[0]
    dest=np.ravel_multi_index(tuple((6-k[sel]-q[1:].astype(int)).T),(13,13,13))
    transverse=np.einsum('ni,aij,nj->na',k[sel],E,k[sel])
    def mixed(z):
        val=(z[:,sel]*z[:,dest])@transverse
        return signs.prod(1)@val/len(signs)
    dt=T/steps
    c=np.cos(w*dt);s=np.sin(w*dt)
    R=mixed(z)
    f,V=force(z);e0=energy(z,p,V)
    drift=0.
    for j in range(1,steps+1):
        if j%16==0 and time.perf_counter()-t0>280:raise TimeoutError()
        p+=.5*dt*f
        z,p=c*z+s*p/w,c*p-s*w*z
        f,V=force(z)
        p+=.5*dt*f
        drift=max(drift,peak((energy(z,p,V)-e0)/e0))
        R+=(1 if j==steps else 2+2*(j%2))*np.exp(-1j*q[0]*j*dt)*mixed(z)
    return R/(3*steps),drift
def view(z):return [z.real.tolist(),z.imag.tolist()]
if __name__=='__main__':
    if Path('realwaves.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('REALWAVES',os.getpid(),flush=True)
    T=8.
    assert len(list(real_components()))==2
    first=solve(25,1.,24,.002,True)[0]
    sig=peak(first-solve(25,1.,24,.002)[0])
    alias=peak(first-solve(40,1.,24,.002)[0])
    assert max(alias,sig)<1.e-10
    exact=reference(T)
    rows=[];previous=None
    for n in (64,128,256,512):
        vals=[]
        for weight in (.004,.002,.001):
            z,drift=solve(25,T,n,weight)
            vals.append((z/weight,drift))
        rough=2*vals[1][0]-vals[0][0];fine=2*vals[2][0]-vals[1][0]
        limit=(4*fine-rough)/3
        rich=(4*limit-previous)/3 if previous is not None else None
        error=peak(limit-exact)
        extrap=None if rich is None else peak(rich-exact)
        rows.append([n,[peak(w-exact) for w,r0 in vals],max(r0 for w,r0 in vals),
                  view(limit),error,extrap,None if rich is None else view(rich)])
        print(n,error,extrap,flush=True)
        previous=limit
    assert rows[-1][4]<rows[0][4] and rows[-1][5]<1.e-3
    save('realwaves',dict(time=T,model_n=40,integration_grid=25,mode_count=13**3,
       weights=[.004,.002,.001],coefficient= view(exact),sign_error=sig,grid_error=alias,
       columns=['steps','raw_errors','energy_drift','coupling_extrapolation','error',
          'time_extrapolation_error','time_extrapolation'],rows=rows),('plateau.py','radiate.py'))
