"""A boundary row constraint. The Hamiltonian assembly does not use an inverse."""
from equalchain import *
from scipy.linalg import solveh_banded
def direct(L,nu):
    x,w,c,A=grid(L);v=x**1.5
    Q=np.diag(np.eye(L+1)[-1])
    Z=np.eye(L+1);B=Q@(A+nu**2/(100*L**2)*Z)
    _,C,_,_=assemble(L,-1)
    R=(np.kron(B,Z)-np.kron(Z,B))/np.sqrt(np.repeat(v,L+1))[None,:]
    H=C@C+R.T@R
    e,M=eigh(H,subset_by_index=(0,1))
    # Compare only after the eigensystem has been computed.
    resp=np.linalg.solve(100*L**2*A+nu**2*Z,Z)
    ideal=(np.sqrt(v)[:,None]*resp).ravel()
    ideal/=np.linalg.norm(ideal)
    z=M[:,0];err=min(np.linalg.norm(z-ideal),np.linalg.norm(z+ideal))
    assert abs(e[0])<1e-10 and e[1]>1e-11 and err<1e-6
    return [L,float(e[0]),float(e[1]),float(err),float(np.linalg.norm(R@z))]
def stats(L,nu):
    x,w,c,A=grid(L);v=x**1.5
    u=.5*np.log(x)
    B=100*L**2*A
    # Solve in three diagonals. Use the original bilinear form for the energy.
    G=solveh_banded(np.stack([np.diag(B)+nu**2,np.r_[np.diag(B,1),0.]]),
               np.eye(L+1),lower=True,overwrite_b=True)
    psi=np.sqrt(v)[:,None]*G
    psi/=np.linalg.norm(psi)
    def energy(Z):
        return float(np.sum(c[None,:]*np.diff(Z/np.sqrt(w)[None,:],axis=1)**2))
    ey=energy(psi);ex=energy(psi.T)
    assert abs(ey-float(np.sum(psi*(psi@B))))<1.e-5
    sharp=float(v@np.diag(B)/v.sum())
    # Independent continuum Green kernel for a Neumann interval.
    a,b=u[0],u[-1]
    k=np.minimum(u[:,None],u[None,:]);j=np.maximum(u[:,None],u[None,:])
    target=np.cosh(nu*(k-a))*np.cosh(nu*(b-j))/(nu*np.sinh(nu*(b-a)))
    discrete=G/np.sqrt(w[:,None]*w[None,:])
    err=peak(discrete-target)
    means=(u@psi**2)/np.sum(psi**2,axis=0)
    var=(u*u@psi**2)/np.sum(psi**2,axis=0)-means**2
    center=L//2
    active=(u>a+.075)&(u<b-.075)
    slope=float(np.polyfit(u[active],means[active],1)[0])
    return [L,err,sharp,ex,ey,float(means[center]-u[center]),float(np.sqrt(var[center])),slope,
            float(np.sum(psi**2,0).min())]
if __name__=='__main__':
    if Path('relfilter.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('RELFILTER',os.getpid(),flush=True)
    nu=80.
    small=[direct(L,nu) for L in (4,8,12,16,20,24,32)]
    samples=[]
    for n in (32,64,128,256,512,1024):
        if time.perf_counter()-t0>210:raise TimeoutError()
        z=stats(n,nu);samples.append(z)
        print('F',n,z[1],z[4],z[7],flush=True)
    assert samples[-1][1]<samples[0][1]/10 and abs(samples[-1][7]-1)<.005
    save('relfilter',dict(cases=small,columns=['L','lowest','second','state_error','endpoint'],
       nu=nu,samples=samples,sample_columns=['L','green_error','sharp_clock_energy','filtered_geometry_energy',
            'filtered_clock_energy','central_bias','central_width','interior_slope','min_clock_probability']),
          ('equalchain.py',))
