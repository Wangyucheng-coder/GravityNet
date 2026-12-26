"""Single-event profile diagnostic for the f^5 propagation phase of a sixth-order MDR.
This is a restricted template check, not a population likelihood or a significance.
"""
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
          "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import scipy
import psutil
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.integrate import quad

FS=4096
DUR=4
N=DUR*FS
DF=1/DUR
FREQ=np.fft.rfftfreq(N,1/FS)
CENTER=16.422
HP=signal.butter(4,18,fs=FS,btype='highpass',output='sos')
DET=('H1','L1')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data():
    path=Path('gw150914_inputs')
    nr=path/'GW150914_4_NR_waveform.txt'
    src={nr.name:sha(nr)}
    t,y=np.loadtxt(nr,unpack=True)
    assert len(t)==2769 and np.max(abs(np.diff(t)-1/FS))<1e-11
    taper=signal.windows.tukey(len(t),.10)
    spline=CubicSpline(t,y*taper,extrapolate=False)
    def waveform(stretch):
        tt=(np.arange(N)/FS+14-CENTER)/stretch
        v=signal.sosfiltfilt(HP,np.nan_to_num(spline(tt)))
        return np.fft.rfft(v)/FS
    measurements=[]
    for det, md in zip(DET,('30a842c8a69f2bc757c8a62f30342cca','4637eb4db39a7fa7d2adc60338068560')):
        p=path/(det[0]+'-'+det+'_LOSC_4_V2-1126259446-32.txt.gz')
        b=p.read_bytes()
        assert hashlib.md5(b).hexdigest()==md
        src[p.name]=sha(p)
        strain=np.loadtxt(io.BytesIO(gzip.decompress(b)))
        assert strain.shape==(32*FS,) and np.isfinite(strain).all()
        a=signal.sosfiltfilt(HP,strain)
        def fftsec(start, win):
            return np.fft.rfft(a[start*FS:start*FS+N]*win)/FS
        hann=signal.windows.hann(N,sym=False)
        pieces=[fftsec(s,hann) for s in list(range(0,11,2))+list(range(18,29,2))]
        period=2*FS*abs(np.array(pieces))**2/(hann @ hann)
        # Median bias for independent exponential periodograms. This is only
        # approximate for overlapping segments and colored, nonstationary data.
        bias=1+sum(1/(2*i+1)-1/(2*i) for i in range(1,(len(pieces)-1)//2+1))
        spectra={'mean':period.mean(0),'median':np.median(period,axis=0)/bias}
        spectra={key:gaussian_filter1d(v,1./DF) for key,v in spectra.items()}
        measurements.append((fftsec(14,signal.windows.tukey(N,.2)),spectra))
    return src,waveform,measurements


def analyze(waveform,measurements,band,psd,stretches,taus,tick,injection=None,details=False):
    use=(FREQ>=band[0]) & (FREQ<=band[1])
    use &= np.abs(FREQ-60*np.rint(FREQ/60))>1.5
    f=FREQ[use]
    # A positive group delay is a negative Fourier phase slope.
    slope=2*np.pi*100/5*(f/100)**5
    ts=np.arange(-int(.024*tick),int(.024*tick)+1)/tick
    radius=int(.01002*tick)
    phase=np.exp(1j*taus[:,None]*slope)
    times=np.exp(2j*np.pi*f[:,None]*ts)
    obs=[]
    trueh=waveform(1.)[use]
    for i,(a,ps) in enumerate(measurements):
        noise=ps[psd][use]
        val=a[use]
        if injection is not None:
            shift=(16 if i==0 else -40)/8192
            val=(.9-.12*i)*trueh*np.exp(-1j*(slope*injection+2*np.pi*f*shift)+.3j*i)
        obs.append((val,noise))
    score=np.full(len(taus),-np.inf)
    best=np.empty((len(taus),5))
    fixed=None
    perdet=np.full((2,len(taus)),-np.inf)
    for scale in stretches:
        template=waveform(scale)[use]
        responses=[]
        for i,(d,sn) in enumerate(obs):
            normal=4*DF*sum(abs(template)**2/sn)
            weighted=4*DF*d*template.conj()/sn/np.sqrt(normal)
            z=(phase*weighted) @ times
            rho2=abs(z)**2
            responses.append(rho2)
            perdet[i]=np.maximum(perdet[i],rho2.max(axis=1)/2)
        h,l=responses
        nearby=maximum_filter1d(l,2*radius+1,axis=1,mode="constant",cval=-1.)
        ix=(h+nearby).argmax(axis=1)
        hh=h[np.arange(len(taus)),ix]
        ll=nearby[np.arange(len(taus)),ix]
        profile=(hh+ll)/2
        if abs(scale-1)<1e-12:
            fixed=profile.copy()
        keep=profile>score
        score=np.maximum(score,profile)
        for it in np.flatnonzero(keep):
            th=ix[it]
            lo,hi=max(0,th-radius),min(len(ts),th+radius+1)
            tl=lo+int(l[it,lo:hi].argmax())
            best[it]=[scale,ts[th],ts[tl],math.sqrt(hh[it]),math.sqrt(ll[it])]
    zero=int(np.argmin(abs(taus)))
    assert abs(taus[zero])<1e-12
    def report(values):
        j=int(np.argmax(values))
        allowed=taus>=-1e-12
        high=float(np.max(values[allowed]))
        accepted=np.flatnonzero(allowed & (values>=high-2))
        return dict(best_us=float(taus[j]*1e6),improvement_over_zero=float(values[j]-values[zero]),
                    nonnegative_improvement=float(high-values[zero]),
                    nonnegative_last_within_two_us=float(taus[accepted[-1]]*1e6),
                    connected_components=int(1+np.sum(np.diff(accepted)>1)),
                    hits_boundary=bool(accepted[-1]==len(taus)-1),
                    profile_snr=float(np.sqrt(2*values[j])))
    top=int(np.argmax(score))
    out=dict(frequency_band_Hz=band,bins=len(f),noise=psd,
             stretch_first_last_count=[float(stretches[0]),float(stretches[-1]),len(stretches)],
             delay_min_max_step_us=[float(k*1e6) for k in (taus[0],taus[-1],taus[1]-taus[0])],
             lag_grid_hz=tick,profiled=report(score),fixed=report(fixed) if fixed is not None else None,
             opt_stretch_Hlag_Llag_Hsnr_Lsnr=best[top].tolist(),at_zero=best[zero].tolist())
    if details:
        out['individual']={t:report(v) for t,v in zip(DET,perdet)}
        out['profile_delta_from_zero_us']=[[int(round(x*1.e6)),round(float(v-score[zero]),6)]
                           for x,v in zip(taus,score) if abs(x)<.000401 and int(round(x*1e6))%20==0]
    if injection is not None:
        out['injected_us']=injection*1e6
        assert abs(taus[top]-injection)<1e-10 and abs(best[top,0]-1.)<1e-10
    return out


def conversion():
    c=299792458.
    mpc=3.085677581491367e22
    z=.09
    h0=67.74e3/mpc
    om=.3089
    i4=quad(lambda u:(1+u)**4/math.sqrt(om*(1+u)**3+1-om),0,z)[0]/h0
    # Leading-order group delay at 100 Hz, in seconds per spacing^4 in metres.
    conv=3/128*(2*np.pi*100/c)**4*i4
    return dict(H0_km_s_Mpc=67.74,omega_m=om,z=z,integral_s=i4,
                seconds_at_100Hz_per_m4_for_C6_1=conv)


def run():
    src,wave,meas=data()
    taus=np.arange(-200,201)*1.e-5
    widths=np.linspace(.94,1.06,25)
    unit=np.arange(-25,26)*1.e-5
    tests=[analyze(wave,meas,[40,260],"median",np.array([.98,1.,1.02]),unit,
                   8192,injection=s*2.e-4) for s in [-1,1]]
    base=analyze(wave,meas,[40,260],"median",widths,taus,8192,details=True)
    variants=[analyze(wave,meas,band,psd,widths,taus,8192)
              for band,psd in [([35,300],"median"),([45,200],"median"),([40,260],"mean")]]
    # Re-evaluate a fixed central delay range with a denser scan and time grid.
    fine=analyze(wave,meas,[40,260],"median",np.linspace(.94,1.06,49),
                 np.arange(-120,121)*2.5e-6,16384)
    c=conversion()
    for w in [base,fine,*variants]:
        p=w['profiled']
        if not p['hits_boundary']:
            p['spacing_m_for_C6_mean']=float((p['nonnegative_last_within_two_us']*1e-6/
               (c['seconds_at_100Hz_per_m4_for_C6_1']*(3./7.)))**.25)
    return dict(inputs=src,main=base,variants=variants,refinement=fine,
                injection_controls=tests,conversion=c,
                scope='One GWOSC template family and two 32 s strains, profile diagnostic only.')


def main():
    if os.name != "nt" or platform.node().split('.')[0].lower() != "accel":
        raise SystemExit("Bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv)!=2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Pass a new result path with assertions enabled.")
    t,c=time.perf_counter(),time.process_time()
    out=dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,
             scipy=scipy.__version__,psutil=psutil.__version__,code_sha256=sha(Path(__file__)),
             result=run(),resources=dict(wall_seconds=time.perf_counter()-t,
             cpu_seconds=time.process_time()-c,peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print("GW150914_CHECK_DONE",out['resources'])


if __name__=="__main__":
    main()
