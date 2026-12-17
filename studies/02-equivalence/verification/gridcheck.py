"""Diagnostic reconstruction of Table 5, following public DCC P2600129-v2.
See the data notice. We implement the grid choices; no downloaded code is run.
"""
from dispersion import *
def compare(which,scale):
    data=inputs(which,scale)
    xa=max(a[1][0] for a in data); xb=min(a[1][-1] for a in data)
    x=np.linspace(xa,xb,10000)
    ell=logs(data,x)
    ys=[]
    for n in (43,83):
        l=ell[:n].sum(axis=0)
        ys.append(np.exp(l-max(l)))
    active=np.flatnonzero(np.maximum(ys[0],ys[1])>.001)
    # Upper end not included in the published plotting grid.
    stop=slice(int(active[0]),int(active[-1]))
    rows=[]
    for y in ys:
        u=x[stop]; f=y[stop]
        C=cumulative_trapezoid(f,x=u,initial=0.); C=C/C[-1]
        q=[float(u[np.searchsorted(C,t)]) for t in (.05,.5,.95)]
        q.append(float(C[np.searchsorted(u,0.)]))
        rec=dict(signed=q)
        if which=='a0':
            def calc(z,d,addzero=False):
                keep=z>=0; m=np.sqrt(z[keep]);r=d[keep]
                if addzero and m[0]>0:
                    m=np.r_[0.,m];r=np.r_[np.interp(0.,z,d),r]
                cdf=cumulative_trapezoid(r,x=m,initial=0.)
                cdf=cdf/cdf[-1]
                return [float(m[0]),float(m[np.searchsorted(cdf,.9)]),float(np.interp(.9,cdf,m))]
            rec.update(paper=calc(u,f),no_tail_cut=calc(x,y),with_zero=calc(u,f,True),
                       full_with_zero=calc(x,y,True))
        rows.append(rec)
    return dict(x_range=[float(xa),float(xb)],threshold=[int(active[0]),int(active[-1])],
                old=rows[0],all=rows[1])
def main():
    if Path('gridcheck.json').exists():raise FileExistsError('Use a fresh directory')
    mass=compare('a0',1e22); quartic=compare('a4',1e24)
    print("PUBLISHED",mass['all'],quartic["all"],flush=True)
    assert abs(mass['all']['paper'][1]-1.92)<.0051
    assert abs(mass['old']['paper'][1]-2.23)<.0051
    assert abs(quartic["all"]["signed"][0]+620)<5.1 and abs(quartic["all"]["signed"][2]-190)<5.1
    ref=json.loads(Path("mass.json").read_text())["A0_mass_prior"]["primary"][1]
    gap=mass["all"]["paper"][1]-ref
    after=mass["all"]["full_with_zero"][2]-ref
    assert abs(after)<.002
    d=dict(files={n:sha(n) for n in ("gridcheck.py","mass.json","dispersion.py","lvk.py","manifest_a4.json","manifest_a0.json")},
           unit_A0="1e-46 eV^2",unit_m="1e-23 eV/c^2",unit_A4="eV^-2",
           keys=["first_mass","next_gridpoint_90","interpolated_90"],
           alpha0=mass,alpha4=quartic,fine_mass=ref,difference=gap,remaining_after_zero_and_interpolation=after)
    write_result("gridcheck",d)
if __name__=="__main__": main()
