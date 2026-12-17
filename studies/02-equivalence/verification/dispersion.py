"""Recombine only published 1-D density grids. See sources.md for credit.
No waveform sample or posterior pairing between different hypotheses is used.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]="1"
import hashlib, time, json, math, platform
from pathlib import Path
start=time.perf_counter();cpu=time.process_time()
import numpy as np, scipy, psutil
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
import lvk
if not __debug__:raise RuntimeError("Enable assertions")
hc=299792458.*6.62607015e-34/(1.602176634e-19*2*math.pi)  # hbar c (eV m)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def inputs(which,scale):
    path=Path("manifest_"+which+".json")
    table=json.loads(path.read_bytes())
    files=lvk.chosen(which)
    assert len(table)==len(files)==83
    curves=[]
    for f in files:
        n=lvk.name(f); p=Path("public")/n
        assert table[n]==[f.file_size,f.CRC,sha(p)]
        x,y=np.loadtxt(p)
        assert x.shape==y.shape==(10000,) and np.all(np.diff(x)>0) and min(y)>=0
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(x))
        norm=np.trapezoid(y,x=x)
        x=x*scale
        z=np.interp(0.,x,y)
        assert 0<z and x[0]<=0<x[-1]
        curves.append((n.split('_')[1]+'_'+n.split('_')[2],x,y/z,float(norm)))
    assert len(set(n for n,*_ in curves))==83
    return curves
def write_result(name,d):
    d["resources"]=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),"peak_wset",None)]
    raw=(json.dumps(d,allow_nan=False,sort_keys=False,separators=(',',':'))+"\n").encode('ascii')
    path=Path(name+".json")
    if path.exists():raise FileExistsError('Use a new folder')
    tmp=path.with_suffix(".tmp");tmp.write_bytes(raw);tmp.rename(path)
    print("RESULT",name,len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
def logs(curves,x,cubic=False):
    L=[]
    for _,q,p,_ in curves:
        assert x[0]>=q[0]-1.e-12 and x[-1]<=q[-1]+1.e-12
        t=PchipInterpolator(q,p)(x) if cubic else np.interp(x,q,p)
        L.append(np.log(np.maximum(t,1.e-250)))
    return np.array(L)
def cumulative(x,ell):
    f=np.exp(ell-np.max(ell));c=cumulative_trapezoid(f,x=x,initial=0.)
    assert c[-1]>0
    return c/c[-1]
def quant(x,c,u):return float(np.interp(u,c,x))
def summary(x,lp):
    z=cumulative(x,lp)
    return [quant(x,z,u) for u in (.05,.5,.95)]+[float(np.interp(0.,x,z)),float(x[np.argmax(lp)]),float(max(lp)-np.interp(0.,x,lp))]
def micro(y):return np.sqrt(12*y)*hc*1.e6
def mapscale(y,ell):
    grid=micro(y)
    # Use the same fine a-grid for the direct a prior. For a^2 use its Jacobian.
    za=cumulative(grid,ell)
    z2=cumulative(y,ell)
    return np.array([quant(grid,za,.90),float(micro(quant(y,z2,.90))),float(grid[np.argmax(ell)])])
def iid_directions(curves,nu,k,n):
    # Isotropic iid directions only. Integrate the likelihood BEFORE taking products.
    r,w=np.polynomial.legendre.leggauss(k)
    t=(r+1)/2; phi=(r+1)*math.pi/8
    z=t[:,None]; C=(z**4+(1-z*z)**2*(np.cos(phi)**4+np.sin(phi)**4)).ravel()
    weight=(w[:,None]*w[None,:]).ravel()/4
    assert abs(weight.sum()-1)<1.e-12 and abs(weight@C-.6)<1.e-12
    d=np.linspace(0.,1.,n)
    y=d*d*7500/(1-nu**2)
    lp=np.zeros_like(y)
    values=-y[:,None]*(C[None,:]-nu**2)
    # Reshape into a sorted vector for the interpolation.
    arg=values.ravel(); order=np.argsort(arg); sortedarg=arg[order]
    tmp=np.empty_like(arg)
    for _,q,p,_ in curves:
        tmp[order]=np.interp(sortedarg,q,p)
        lp+=np.log(np.maximum(tmp.reshape(n,-1)@weight,1.e-250))
    return mapscale(y,lp),float(lp[-1]-max(lp))
def main():
    if Path("dispersion.json").exists():raise FileExistsError("Already complete")
    print("BEGIN_A4",os.getpid(),flush=True)
    data=inputs('a4',1.e24)  # 1 peV^-2 = 10^24 eV^-2
    norm=[d[3] for d in data]
    support=[max(v[1][0] for v in data),min(v[1][-1] for v in data)]
    x=np.linspace(-7500,4000,46001)
    l=logs(data,x)
    total=l.sum(axis=0)
    headline=summary(x,total)
    alt=summary(x[::2],logs(data,x[::2],True).sum(axis=0))
    ref3=summary(x,l[:43].sum(axis=0))
    assert abs(headline[0]+620)<20 and abs(headline[2]-190)<20 and abs(headline[3]-.825)<.02,headline
    assert max(abs(np.array(alt)[:3]-np.array(headline)[:3]))<3.
    log0=np.interp(0.,x,total)
    tails=[float(total[j]-log0) for j in (0,-1)]
    assert max(tails)<-20
    # Conditioning on A4<=0, and diagnostic sensitivity to each event.
    y=np.linspace(0.,math.sqrt(7500),10001)**2
    ell=np.interp(-y,x,total)
    aeff=mapscale(y,ell)
    coarse=mapscale(y[::4],ell[::4])
    assert max(abs(aeff[:2]-coarse[:2]))<.01
    loo=[]; omitted=[]
    for i in range(len(l)):
        sub=total-l[i]
        z=mapscale(y,np.interp(-y,x,sub))[1]
        loo.append((float(z),data[i][0]))
        omitted.append((summary(x,sub)[3],data[i][0]))
    angles=[]
    for nu in (0.,.5):
        central=aeff/math.sqrt(.6-nu**2)
        a0,_=iid_directions(data,nu,10,701)
        a1,tail=iid_directions(data,nu,18,1401)
        print("ANGULAR",nu,a1,tail,flush=True)
        assert max(abs(a0[:2]-a1[:2]))<.03 and tail<-10
        angles.append(dict(nu=nu,mean=central.tolist(),axis=(aeff/math.sqrt(1-nu**2)).tolist(),
                           diag=(aeff/math.sqrt(1/3-nu**2)).tolist(),iid=a1.tolist(),
                           iid_check=a0.tolist(),iid_logtail=tail))
    chart=[[int(xx),round(float(np.exp(np.interp(xx,x,total)-max(total))),7)]
           for xx in range(-1200,901,25)]
    out=dict(files={p:sha(p) for p in ("dispersion.py","lvk.py","manifest_a4.json")},
          central_directory=sha("central_4.bin"),
          env=[platform.system(),platform.python_version(),np.__version__,scipy.__version__,psutil.__version__],
          distribution="A4 [eV^-2], flat prior in signed A4",
          sources=83,norm_range=[min(norm),max(norm)],common_support=support,
          columns=["p05","p50","p95","Pnegative","MLE","dlnL_over_0"],all=headline,old43=ref3,
          alt_pchip=alt,log_tails=tails,um_columns=["flat_length_p90","flat_squared_p90","maximum_likelihood"],
          effective_um=aeff.tolist(),coarse=coarse.tolist(),angles=angles,
          loo_effective_flat_sq=[min(loo),max(loo)],loo_Pnegative=[min(omitted),max(omitted)],
          chart_A4_relative_likelihood=chart)
    write_result("dispersion",out)
if __name__=="__main__":main()
