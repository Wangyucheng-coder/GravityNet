"""Cross-checks with published constraints, dimensions, and internally solved models.
No fresh experimental data are claimed here. Reference constants and assumptions
are listed in the accompanying manuscript. Uses the verified GWTC-4 A4 kernels.
"""
from dispersion import *
import sympy as sy
from scipy.integrate import quad
c=299792458.
h=6.62607015e-34/1.602176634e-19
pc=648000/math.pi*149597870700.
def expansion():
    # Derive the quartic and sixth order terms for the squared energy.
    x,nu,U,W=sy.symbols("x nu U W")
    branch=x**2-U*x**4/12+W*x**6/360
    w2=sy.expand(branch+nu**2*branch**2/12+nu**4*branch**3/90)
    assert sy.factor(w2.coeff(x,4))==(nu**2-U)/12 or sy.simplify(w2.coeff(x,4)-(nu**2-U)/12)==0
    assert sy.simplify(w2.coeff(x,6)-(W/360-nu**2*U/72+nu**4/90))==0
    # Non-tiny physical momenta. The exact radial group velocity is the
    # derivative of the arcsin branch for a fixed wave-vector direction.
    out=[]
    for tau in (0.,.5):
        for direction in [(1.,0,0),(1.,1.,0),(1.,1.,1),(2.,-1.,3.)]:
            n=np.array(direction,dtype=float); n=n/np.linalg.norm(n)
            U4=np.sum(n**4)
            def freq(p):
                z=2*np.sqrt(np.sum(np.sin(n*p/2)**2))
                return z if tau==0 else 2*np.arcsin(tau*z/2)/tau
            p=.02
            g=np.sum(n*np.sin(n*p))/(2*np.linalg.norm(np.sin(n*p/2))*math.sqrt(1-tau*tau*sum(np.sin(n*p/2)**2)))
            ref=(freq(p+1.e-6)-freq(p-1.e-6))/(2.e-6)
            assert abs(ref-g)<1.e-9
            rg=abs(g-1+(U4-tau*tau)*p*p/8)
            assert rg<2.e-9
            out.append([float(tau),float(U4),float(g),float(rg)])
    return {"quartic":str(w2.coeff(x,4)),"sixth":str(w2.coeff(x,6)),
            "max_group_error":max(v[-1] for v in out)}
def external():
    # Normalized statistical diagnostics. Combining independent errors in
    # quadrature is illustrative, not a reconstruction of experimental fits.
    eta_err=math.hypot(2.3,1.5)*1e-15
    eta=-1.5e-15
    dp=(.999963-1.)/.000063
    cass=(1.000021-1.)/.000023
    # Continuous-time massive scalar with unscreened universal strength one.
    length=38.6e-6
    cosmosH=67.74*1000/(1e6*pc)
    omega=.3089
    z=.1
    integral=quad(lambda z:(1+z)**2/math.sqrt(omega*(1+z)**3+1-omega),0,z)[0]/cosmosH
    analytic=(math.sqrt(omega*(1+z)**3+1-omega)-1)*(2/(3*omega*cosmosH))
    assert abs(integral/analytic-1)<1.e-12
    examples=[]
    for a in (1.,10.,20.,30.,50.):
        A=-.6*(a*1e-6/hc)**2/12
        speed=1.5*A*(h*100.)**2
        phase=-math.pi*A*h*h*100**3*integral
        examples.append([a,A,speed,phase])
    # For a massless excitation with the same one-particle stencil throughout
    # the whole Brillouin zone. Not assumed for real gamma rays.
    cutoff=[(2*math.sqrt(3) if tau==0 else 2*math.asin(tau*math.sqrt(3))/tau)*hc/1.4e15 for tau in (0.,.5)]
    return dict(h_eVs=h,hbarc_eVm=hc,conditional_summary_pulls=dict(TiPt=eta/eta_err,SEP=.5/1.8,
            clock=.19/2.48,pulsar=dp,Cassini=cass),TiPt_one_sigma=eta_err,
            TiPt_gaussian95=[eta-1.95996398454*eta_err,eta+1.95996398454*eta_err],
            alpha1_mass_threshold_eV=hc/length,alpha1_frequency_Hz=c/(2*math.pi*length),
            graviton_100Hz_eV=h*100,graviton_100Hz_J=6.62607015e-32,
            bound_mg_over_hf_at100=1.92e-23/(100*h),mg100_group_shift=-.5*(1.92e-23/(100*h))**2,
            retardation=DIST(),frequency_parameters=[z,cosmosH,omega,integral],
            rows=["a_um","A4_eVm2","group_shift_100Hz","phase_rad_100Hz_z0p1"],
            predictions=examples,photon_if_same_band_cutoff_m=cutoff)
def DIST():
    flight=26.e6*pc/c
    return [(1.74-10)/flight,1.74/flight]
def safe_check():
    # The auxiliary PCHIP check in dispersion.py can warn when computing
    # harmonic means of slopes in machine-zero tails. Recheck it on log PDFs.
    import warnings
    data=inputs("a4",1e24)
    x=np.linspace(-7500,4000,23001)
    ll=np.zeros_like(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error",RuntimeWarning)
        for _,q,p,_ in data:
            k=PchipInterpolator(q,np.log(np.maximum(p,1e-150)))
            ll+=k(x)
    ref=json.loads(Path("dispersion.json").read_bytes())
    result=summary(x,ll)
    assert max(abs(np.array(result[:3])-ref["all"][:3]))<.05
    assert abs(result[3]-ref['all'][3])<2e-5
    ll0=np.interp(0.,x,ll)
    ratios=[]
    for a in (1.,10.,20.,30.,50.):
        A=-.6*(a*1e-6/hc)**2/12
        ratios.append([a,math.exp(np.interp(A,x,ll)-ll0)])
    return dict(safe_log_interpolation=result,likelihood_relative_to_zero=ratios)
def main():
    if Path("tests.json").exists(): raise FileExistsError("Use new folder")
    print("BEGIN_TESTS",os.getpid(),flush=True)
    d=dict(files={n:sha(n) for n in ("tests.py","lvk.py","dispersion.py","dispersion.json","manifest_a4.json")},
           env=[platform.system(),platform.python_version(),np.__version__,scipy.__version__,sy.__version__],
           expansion=expansion(),observations=external(),safe=safe_check())
    write_result("tests",d)
if __name__=="__main__":main()
