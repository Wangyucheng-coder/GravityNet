"""Recover the integrated *original* longitudinal modes along identical null paths.
Use the creator-creator kernel of the same evolved Gaussian reference throughout.
"""
from movingvac import *
def run(n,m):
    h=2*math.pi/n
    steps=n//4
    a=np.arange(n)
    raw=np.zeros(n,complex);recon=np.zeros_like(raw)
    edge=np.ones(n,dtype=bool)
    edge[:n//4+1]=False;edge[3*n//4:]=False
    zero=(a==0)|((m-a)%n==0)
    slope_max=0.
    for j,u,v in trajectory(n):
        old,new,grad,start,end=observe(n,m,j,u,v)
        phase=np.exp(-1j*m*j*h)
        if j==0:recon+=start
        raw+=phase*h*old
        recon+=phase*h*new
        slope_max=max(slope_max,norm2(new))
    recon-=phase*end
    discrepancy=peak(raw-recon)
    assert discrepancy<1e-8
    return [n,m,norm2(raw),norm2(raw[zero]),norm2(raw[edge]),norm2(old),norm2(new),
            slope_max,discrepancy,norm2(raw[:8])+norm2(raw[-7:])]
if __name__=='__main__':
    if Path('smearwave.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('SMEARWAVE',os.getpid(),flush=True)
    data=[]
    for m in (0,1,3,-3):
        out=[]
        for n in (32,64,128,256,512,1024,2048):
            if time.perf_counter()-t0>210:raise TimeoutError()
            z=run(n,m);out.append(z)
        print(m,'%.9g %.6g %.6g %.6g'%(z[2],z[4],z[7],z[8]),flush=True)
        data.append(out)
    save('smearwave',dict(modes=[0,1,3,-3],cases=data,columns=['N','m','original_integrated',
       'zero_mode_pairs','high_slice','instant_old','instant_new','peak_new','comparison',
       'low_slice']),('movingvac.py',))
