"""Off-event real-noise controls and an independent Fourier-delay sign check."""
import gzip
import io
from pathlib import Path
from gw150914 import (FS, N, HP, DF, FREQ, DET, data, analyze, signal, np)
from adm_flow import record


def centroid():
    # A Gaussian analytic packet, inverse transformed after a propagation
    # phase. The time centroid is compared to the derivative at fixed sign.
    f=np.fft.fftfreq(N,1/FS)
    t=(np.arange(N)-N//2)/FS
    tau=50e-6
    out=[]
    for center in (100.,200.):
        z=np.exp(-.5*((f-center)/3)**2)
        a=np.fft.fftshift(np.fft.ifft(z))
        b=np.fft.fftshift(np.fft.ifft(z*np.exp(-2j*np.pi*tau*f**5/(5*100.**4))))
        delay=float((t @ (abs(b)**2-abs(a)**2))/sum(abs(a)**2))
        target=float(tau*np.sum((f/100.)**4*z*z)/np.sum(z*z))
        assert delay>0 and abs(delay-target)<5e-12
        out.append(dict(center_Hz=center,shift_seconds=delay,expected=target))
    return out


def run():
    sources,wave,measurements=data()
    timed=centroid()
    path=Path('gw150914_inputs')
    band=[40,260]
    use=(FREQ>=40)&(FREQ<=260)&(np.abs(FREQ-60*np.rint(FREQ/60))>1.5)
    tpl=wave(1.)
    times=(0,4,8,20,24,28)
    y=[]
    sources_raw=[]
    for k,(det,snr) in enumerate(zip(DET,(19.,13.))):
        file=path/(det[0]+'-'+det+'_LOSC_4_V2-1126259446-32.txt.gz')
        x=signal.sosfiltfilt(HP,np.loadtxt(io.BytesIO(gzip.decompress(file.read_bytes()))))
        noise=measurements[k][1]["median"]
        initial=snr/np.sqrt(4*DF*sum(abs(tpl[use])**2/noise[use]))
        shift=(16 if k==0 else -40)/8192
        h=initial*tpl*np.exp(-2j*np.pi*FREQ*shift+1j*k*np.pi)
        y.append(h)
        sources_raw.append([np.fft.rfft(x[FS*a:FS*a+N]*signal.windows.tukey(N,.2))/FS for a in times])
    rows=[]
    taus=np.arange(-60,61)*1e-5
    stretches=np.linspace(.94,1.06,25)
    trials=[([a[i] for a in sources_raw],t) for i,t in enumerate(times)]
    trials.append(([a[0] for a in measurements],"event"))
    for pieces,t in trials:
        is_event=t=="event"
        inputs=[(a if is_event else a+y[i], measurements[i][1]) for i,a in enumerate(pieces)]
        v=analyze(wave,inputs,band,"median",stretches,taus,8192)
        p=v["profiled"]
        rows.append(dict(time_s=t,injected_zero=not is_event,
                         best_us=p["best_us"],loss_at_zero=p["improvement_over_zero"],
                         best_stretch=v["opt_stretch_Hlag_Llag_Hsnr_Lsnr"][0],
                         profile_snr=p["profile_snr"],hits_boundary=p['hits_boundary']))
        print(t,p["best_us"],p["improvement_over_zero"],flush=True)
    return dict(inputs=sources,centroids=timed,signal_snr=[19,13],samples=rows,
                shared_noise_PSD=True,band=band)


if __name__=='__main__':
    record('gw_controls',run,('gw150914.py',))
