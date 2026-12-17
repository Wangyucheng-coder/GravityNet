"""Leading radiative test on the Double Pulsar. Dimensionless Pdot, masses in M_sun."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import time,sys,math,hashlib,json,platform
from pathlib import Path
start=time.perf_counter();cpu=time.process_time()
import numpy as np,scipy,psutil
from scipy.integrate import quad
if not __debug__:raise RuntimeError("Assertions required.")
from math import pi,cos,sin,sqrt
def power_average(e):
    # Dimensionless mean motion and semimajor axis both 1.
    def p(E):
        r=1-e*cos(E); beta=sqrt(1-e*e)
        x=np.array([cos(E)-e,beta*sin(E),0.])
        v=np.array([-sin(E),beta*cos(E),0.])/r
        a=-x/r**3
        j=-v/r**3+3*x*np.dot(x,v)/r**5
        D=np.outer(j,x)+3*np.outer(a,v)
        D=D+D.T
        D-=np.eye(3)*np.trace(D)/3
        return float(r*np.sum(D**2)/(32*2*pi))
    average,err=quad(p,0,2*pi,epsabs=3e-13,epsrel=1e-12)
    ref=(1+73*e**2/24+37*e**4/96)/(1-e**2)**3.5
    assert abs(average/ref-1)<1e-10
    return [average,ref,err]
def main():
    path=Path("radiation.json")
    if path.exists():raise FileExistsError("Use a fresh directory")
    c=299792458.; T=1.3271244e20/c**3
    ma,mb=1.338185,1.248868
    Pb=.1022515592973*86400; ecc=.087777023
    meas=-1.247782e-12;meas_err=.000079e-12
    pub=-1.247810e-12; higher=-1.75e-17
    power=power_average(ecc)
    pred=-(192*pi/5)*(2*pi*T/Pb)**(5/3)*ma*mb/(ma+mb)**(1/3)*power[0]
    print("PDOT",pred,pub,meas,flush=True)
    assert abs(pred/pub-1)<1e-5
    obj=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        env=[platform.system(),platform.python_version(),np.__version__,scipy.__version__,psutil.__version__],
        assumptions="GR-timing masses and universal massless tensor, no extra light radiation",
        T_sun=T,mA=ma,mB=mb,period_s=Pb,eccentricity=ecc,enhancement=power,
        checks=[power_average(v) for v in [0.,.4,.72]],
        Pdot=pred,published_leading=pub,observed=meas,sigma_observed=meas_err,
        ratio_obs_over_pred=meas/pred,obs_only_pull=(pred-meas)/meas_err,
        reference_3p5PN_increment=higher,ratio_using_increment=meas/(pred+higher),
        published_full_ratio=[.999963,.000063],f_gw_2=2/Pb,
        resources=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),"peak_wset",None)])
    raw=(json.dumps(obj,indent=1,allow_nan=False)+"\n").encode("ascii")
    tmp=path.with_suffix(".tmp");tmp.write_bytes(raw);tmp.rename(path)
    print("DONE_RAD",len(raw),hashlib.sha256(raw).hexdigest())
if __name__=="__main__": main()
