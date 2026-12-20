"""Two choices of one binary contact. Endpoint observability and the reduced gap."""
from equalchain import *
import mpmath as mp
mp.mp.dps=96
def largest(L):
    # Compute the largest eigenvalue independently by positive LDL pivots.
    b=[mp.mpf(3*L+2*j) for j in range(L+1)]
    c=[2*x*y/(x+y) for x,y in zip(b,b[1:])]
    diag=[x*(y+z) for x,y,z in zip(b,[0]+c,c+[0])]
    sq=[s*s*x*y for s,x,y in zip(c,b,b[1:])]
    low=mp.mpf(0);high=mp.mpf(100*L*L)
    for k in range(292):
        t=(low+high)/2
        h=t-diag[0]
        for i,s in enumerate(sq):
            if h<=0:break
            h=t-diag[i+1]-s/h
        if h<=0:low=t
        else:high=t
    lam=(low+high)/2
    y=[mp.mpf(1)];e=[mp.sqrt(v) for v in sq]
    for i in range(L):
        y.append(((lam-diag[i])*y[i]-(e[i-1]*y[i-1] if i else 0))/e[i])
    assert min(y)>0
    norm=mp.fsum(x*x for x in y)
    res=abs((lam-diag[L])*y[L]-e[-1]*y[L-1])/mp.sqrt(norm)
    assert res<mp.mpf('1e-60')
    return [float(lam/(100*L*L)),float(-mp.log10(norm)),float(y[-1]**2/norm),float(res)]
def one(L):
    x,w,c,A=grid(L)
    lam,z=eigh_tridiagonal(np.diag(A),np.diag(A,1),lapack_driver='stev')
    f=z[:,1:]/np.sqrt(w[:,None])
    jump=np.diff(f,axis=0)
    err=peak(f[-1]**2-f[0]**2-((w[:-1]-w[1:])/(w[:-1]+w[1:]))@(jump*jump))
    peakdata=largest(L)
    assert err<1e-6 and abs(peakdata[0]-lam[-1])<1e-11 and abs(peakdata[2]-z[-1,-1]**2)<1e-10
    gap=float(np.diff(lam).min())
    obs=float((z[-1,:]**2).min())
    assert gap>1/(5000*L**4) and obs>1/(125*L**3)
    return [L,gap,obs,err,*peakdata]
def direct(L):
    out=[L]
    for side in (-1,0):
        v,C,P,H=assemble(L,side)
        e,Z=eigh(H,subset_by_index=(0,1))
        residual=float(np.linalg.norm(H@Z-Z*e))
        out.extend([float(e[1]),residual])
        assert residual<1.e-10
    return out
if __name__=='__main__':
    if Path('endgap.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('ENDGAP',os.getpid(),flush=True)
    rows=[]
    for L in (4,8,12,16,20,24,32,48,64,96,128,192,256):
        if time.perf_counter()-t0>200:raise TimeoutError()
        z=one(L);print('S',L,z[2],z[5],flush=True);rows.append(z)
    gaps=[direct(L) for L in (4,8,12,16,20,24,32)]
    save('endgap',dict(rows=rows,gaps=gaps,columns=['L','min_jacobi_spacing',
         'min_upper_weight','flux_identity','top','log10_lower_top_weight',
         'upper_top_weight','mp_eigen_error'],gap_columns=['L','upper_contact','residual',
         'lower_contact','residual'],mpmath=mp.__version__,digits=mp.mp.dps),('equalchain.py',))
