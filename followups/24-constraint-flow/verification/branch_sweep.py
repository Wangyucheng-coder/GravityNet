"""Record finite trajectories AND breakdowns. Never serialize a non-finite value."""
from adm_flow import initial, rk4, record, largest, metric, np, torch
from staggered import Native
from branch_probe import unsolved


def chart(n,t,shear):
    u = torch.arange(n)*2*np.pi/n
    coord = torch.stack(torch.meshgrid(u,u,u,indexing='ij'),-1)
    m = torch.tensor([-.13,-.11,-.08])
    s = m.sum()
    amp = torch.tensor([.15,.11,.13])
    phase = torch.tensor([.11,.39,-.25])
    l = torch.tensor([[1.,shear,shear],[0.,1.,shear],[0.,0.,1.]])
    inv = torch.linalg.inv(l)
    a2 = (1+2*s*t)**((2*m-s)/(2*s))
    gm, pm = l.T @ torch.diag(a2) @ l, inv @ torch.diag(m/a2) @ inv.T
    conf, mom = [], []
    for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]:
        d = torch.zeros(3)
        if i!=j:
            d[i] = d[j] = np.pi/n
        b = 1+amp*torch.cos(coord+phase+d)
        w = b[...,i]*b[...,j]
        conf.append(gm[i,j]*w)
        mom.append((1 if i==j else 2)*pm[i,j]*b.prod(-1)/w)
    p0 = torch.sqrt(s**2-2*(m @ m))
    vol = (1+amp*torch.cos(coord+phase)).prod(-1)
    q = torch.stack(conf+[torch.ones_like(vol)*p0*torch.log(1+2*s*t)/(2*s),
                          torch.zeros_like(vol)],-1)
    p = torch.stack(mom+[p0*vol,torch.zeros_like(vol)],-1)
    return (q,p),vol**(-5),torch.zeros((n,n,n,3))


def trajectory(cls,n,r,steps,shear,stop=.1):
    f = cls(n,r)
    y, lapse, shift = chart(n,0.,shear)
    init = largest(f.fields(*y))
    out = dict(n=n,r=r,steps=steps,shear=shear,initial=init,target_time=stop)
    last = 0.
    peak = 0.
    margin = 10.
    for t in range(1,steps+1):
        y = rk4(f,y,lapse,shift,stop/steps,1)
        if not all(bool(torch.isfinite(z).all()) for z in y):
            out.update(status="nonfinite",failure_step=t)
            break
        maxval = max(largest(z) for z in y)
        if maxval > 100.:
            out.update(status="amplitude_guard",failure_step=t)
            break
        g = metric(f.at_vertex(y[0])[...,:6]) if hasattr(f,'at_vertex') else metric(f.value(y[0])[...,:6])
        mineig = float(torch.linalg.eigvalsh(g).min())
        margin = min(margin,mineig)
        if mineig <= 0.:
            out.update(status="lost_positive_metric",failure_step=t)
            break
        peak = max(peak,maxval)
        last = t*stop/steps
        if t*2 == steps:
            probe = chart(n,last,shear)[0]
            out["half_time_g_error"] = largest(y[0]-probe[0])
    else:
        exact = chart(n,stop,shear)[0]
        u = f.fields(*y)
        if not torch.isfinite(u).all():
            out.update(status="nonfinite_constraint",failure_step=steps)
        else:
            out.update(status="finished", C=largest(u[...,0]),D=largest(u[...,1:]),
                       g_error=largest(y[0][...,:6]-exact[0][...,:6]),
                       pi_error=largest(y[1][...,:6]-exact[1][...,:6]),
                       phi_error=largest(y[0][...,6]-exact[0][...,6]))
    out.update(last_valid_time=last,peak_before_stop=peak,metric_margin_checked=margin)
    print("track",n,r,steps,shear,out["status"],flush=True)
    return out


def test():
    probes = [unsolved(n,r) for n,r in [(9,1),(13,1),(17,1),(13,3),(17,3),(17,5),(17,7),(21,9)]]
    settings = [(9,1,16,1.),(9,1,32,1.),(9,1,64,1.),(9,1,16,0.),
                (9,1,16,.25),(13,3,16,1.),(17,3,16,1.),(17,5,16,1.),(17,7,16,1.),
                (21,9,16,1.),(21,9,32,1.)]
    trials = [trajectory(Native,*case) for case in settings]
    return dict(off_shell=probes,trajectories=trials)


if __name__=='__main__':
    record('branch_sweep',test,('staggered.py','triaxial.py','branch_probe.py'))
