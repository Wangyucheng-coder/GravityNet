"""Three identical cells and their exact exchange doublet, with independent controls."""
import hashlib
import json
import itertools
import math
import os
from pathlib import Path
import platform
import sys
import time

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import psutil
import scipy


def norm(a):
    return float(np.linalg.norm(a, 2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(f, dependencies=()):
    if os.name!='nt' or platform.node().split('.')[0].casefold()!='accel':
        raise SystemExit("Original evidence runs on the designated Windows PC.")
    if psutil.virtual_memory().available<3*1024**3:
        raise RuntimeError("Require 3 GiB free.")
    if not __debug__ or len(sys.argv)!=2 or Path(sys.argv[1]).exists():
        raise SystemExit("Enable assertions and supply one new output path.")
    wall,cpu=time.perf_counter(),time.process_time()
    entry=Path(sys.argv[0])
    deps=sorted(set(("triple_cell.py",)+tuple(dependencies))-{entry.name})
    out=dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,
             scipy=scipy.__version__,psutil=psutil.__version__,code_sha256=digest(entry),
             dependencies={name:digest(entry.with_name(name)) for name in deps},result=f(),
             resources=dict(wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,
                            peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as file:
        json.dump(out,file,indent=2,allow_nan=False)
        file.write("\n")
    print("EX26_DONE",entry.name,out["resources"])


def swap(d, i, j):
    v = np.arange(d**3).reshape((d,)*3)
    return np.eye(d**3)[np.swapaxes(v,i,j).reshape(-1)]


def test_cell(spectrum):
    d=len(spectrum)
    rng=np.random.default_rng(87454)
    W=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))[0]
    h=(W*np.array(spectrum)) @ W.conj().T
    I=np.eye(d)
    prod=lambda a,b,c:np.kron(a,np.kron(b,c))
    bare=prod(h,I,I)+prod(I,h,I)+prod(I,I,h)
    ab,bc,ac=swap(d,0,1),swap(d,1,2),swap(d,0,2)
    z,x=-ab,(bc-ac)/math.sqrt(3)
    y=1j*x @ z
    cls=ab+bc+ac
    words=[prod(W[:,int(j==0)],W[:,int(j==1)],W[:,int(j==2)]) for j in range(3)]
    odd=(words[0]-words[1])/np.sqrt(2.)
    even=(words[0]+words[1]-2*words[2])/np.sqrt(6.)
    emb=np.column_stack([odd,even])
    center=2*spectrum[0]+spectrum[1]
    model=bare+cls/3.
    e,u=np.linalg.eigh(model)
    expected=min(1-(spectrum[1]-spectrum[0]),spectrum[1]-spectrum[0],
                 spectrum[2]-spectrum[1],spectrum[2]-spectrum[0]-1)
    gap=float(e[2]-e[1])
    px=np.array([[0.,1.],[1.,0.]])
    py=1j*px @ np.diag([1.,-1.])
    pz=np.diag([1.,-1.])
    defect=max(norm(a @ emb-emb @ b) for a,b in [(x,px),(y,py),(z,pz)])
    spectral=norm(emb @ emb.conj().T-u[:,:2] @ u[:,:2].conj().T)
    assert max(abs(e[0]-center),abs(e[1]-center),abs(gap-expected),defect,spectral)<2e-10
    assert norm(cls @ cls @ cls-9*cls)<1.e-12
    test=np.diag([0.,.07]+[0.]*(d-2))
    dh=W @ test @ W.conj().T
    const_shift=bare+.07*np.eye(d**3)
    split=bare+prod(dh,I,I)
    matched=norm(bare @ ab-ab @ bare)
    shifted=norm(const_shift @ ab-ab @ const_shift)
    broken=norm(split @ ab-ab @ split)
    assert matched<1e-12 and shifted<1e-12 and abs(broken-.07)<1e-12
    ctl=[]
    for gamma in (0., 1/3, .6):
        a,b=np.linalg.eigh(bare+gamma*cls)
        ground_count=int(np.count_nonzero(abs(a-a[0])<1.e-8))
        clsval=float(np.real(np.vdot(b[:,0],cls @ b[:,0])))
        ctl.append(dict(exchange=gamma,ground_multiplicity=ground_count,
                        swap_sum=clsval,min_energy=float(a[0])))
    assert abs(ctl[0]["swap_sum"]-3)<1e-10 and abs(ctl[-1]["swap_sum"]+3)<1e-10
    clock_error=0.
    prob_error=0.
    for ph in np.arange(19)*2*np.pi/19:
        clock=W[:,0]+np.exp(-1j*ph)*W[:,1]
        actual=clock.conj() @ odd.reshape(d,-1)
        desired=np.kron((W[:,0]-np.exp(-1j*ph)*W[:,1])/np.sqrt(2),W[:,0])
        clock_error=max(clock_error,norm(np.outer(actual,actual.conj())-np.outer(desired,desired.conj())))
        prob_error=max(prob_error,abs(float(np.vdot(actual,actual).real)-1))
    assert max(clock_error,prob_error)<1e-11
    return dict(single_dimension=d,full_dimension=d**3,levels=list(spectrum),
                predicted_energy=center,actual_gap=gap,predicted_gap=expected,subspace_residual=spectral,
                pauli_residual=defect,clock_projector_error=clock_error,clock_probability_error=prob_error,
                matched_work=matched,constant_shift_work=shifted,detuned_work=broken,controls=ctl)


def run():
    file=Path(__file__).with_name("schur_path.json")
    assert digest(file)=="e772f51858091e4630258b189c0f06d11a53468b4ceda567a31aaae98c1cc54a"
    report=json.loads(file.read_bytes())
    last=report["results"]["cases"][-1]
    assert last['J']==24 and last['relay_cost']==48000000
    levels=last['end']['levels']
    tests=[test_cell(levels),test_cell(levels+[2.9,3.1,4.8])]
    return dict(input_levels=levels,analytic_single_dimension=32768,
                analytic_triple_dimension=32768**3,tests=tests,
                scope="Dense checks use the recorded first three energies, and a six-level extension. The large product is treated by symmetry.")


if __name__=='__main__':
    record(run,('schur_path.json',))
