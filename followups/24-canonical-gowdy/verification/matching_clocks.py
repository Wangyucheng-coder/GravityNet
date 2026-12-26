"""A static Hamiltonian for two flippable matching loops and a shared geometry."""
import hashlib
import json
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
from scipy.linalg import expm

I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
Z = np.diag([1.,-1.])
n = (I-Z)/2
xx, zz = np.kron(X,I), np.kron(I,X)
qA, qB = np.kron(n,I), np.kron(I,I-n)
ket = np.eye(4)
d = (ket[:,0]-ket[:,3])/np.sqrt(2)
bright = (ket[:,0]+ket[:,3])/np.sqrt(2)
emb = np.kron(I,d.reshape(-1,1))
emb_b = np.kron(I,bright.reshape(-1,1))
P = emb@emb.T
Ig = np.eye(8)
HBAR = .8

def norm(a):
    return float(np.linalg.norm(a,2))

def mate():
    g = .7*X+.12*Z
    clock_rate = 1.2*I+.21*Z
    gamma = .44*I+.13*X
    omega = 1.35
    def full(o1,o2,g1,g2):
        return (np.kron(g,np.eye(4))+np.kron(clock_rate,o1*qA+o2*qB)
                + np.kron(g1,xx)+np.kron(g2,zz))
    fullH = full(omega,omega,gamma,gamma)
    geom = g+omega*clock_rate
    en, u = np.linalg.eigh(geom)
    actual_eig = np.linalg.eigvalsh(fullH)
    psi = emb @ u[:,0]
    leak = norm((Ig-P)@fullH@emb)
    relay_mismatch = full(omega,omega,gamma+0.19*I,gamma)
    detuned = full(omega+.22,omega,gamma,gamma)
    detuned_floor = norm((Ig-P)@detuned@emb)
    mismatch_floor = norm((Ig-P)@relay_mismatch@emb)
    both = full(omega+.22,omega,gamma+0.19*I,gamma)
    assert leak < 1e-12 and norm(fullH@emb-emb@geom) < 1e-12
    assert detuned_floor > .05 and mismatch_floor > .05
    assert norm(fullH@psi-en[0]*psi) < 1e-12
    assert en[0]-actual_eig[0]>.01

    maxeq = 0.
    maxprob = 0.
    proj_sum = np.zeros((2,2),complex)
    phases = np.arange(16)*(2*np.pi/16)
    # Before applying the clock POVM change the second plaquette label to
    # material occupation 1-n_B. The full Hamiltonian kept both labels.
    psi_matter = (np.kron(I,X)@d).reshape(2,2)
    for ph in phases:
        clockket=np.array([1,np.exp(-1j*ph)])
        proj_sum += np.outer(clockket,clockket.conj())/len(phases)
        conditioned = clockket.conj() @ psi_matter
        prob = np.linalg.norm(conditioned)**2
        init = np.array([1.,-1.])/np.sqrt(2)
        target = np.diag([1,np.exp(-1j*ph)])@init
        # Quantum states agree up to a global phase, including the sign
        # introduced by swapping the labels of the second loop.
        actual = np.outer(conditioned,conditioned.conj())
        expected = np.outer(target,target.conj())
        maxeq = max(maxeq,norm(actual-expected))
        maxprob = max(maxprob,abs(prob-1))
    assert max(maxeq,maxprob,norm(proj_sum-I)) < 1e-12
    after = [norm((Ig-P)@expm(-1j*h/HBAR*1.4)@emb) for h in
             (fullH,detuned,relay_mismatch,both)]
    assert after[0] < 1e-12 and min(after[1:])>.04
    return {"physical_hilbert_dimension":8,"shared_rate_min_eigenvalue":float(
                np.linalg.eigvalsh(clock_rate)[0]),
            "geometry_rate_commutator_norm":norm(g@clock_rate-clock_rate@g),
            "dark_subspace_leakage_norm":leak,"geometry_hamiltonian_identity_residual":
                norm(fullH@emb-emb@geom),
            "lowest_dark_energy":float(en[0]),"full_ground_energy":float(actual_eig[0]),
            "lowest_dark_minus_full_ground":float(en[0]-actual_eig[0]),
            "bright_and_dark_same_variation_diagonal":norm(emb_b.T@fullH@emb_b-geom),
            "mismatched_flip_offblock_norm":mismatch_floor,
            "detuned_material_offblock_norm":detuned_floor,
            "leakage_after_runtime_1_4":[float(x) for x in after],
            "leakage_order":["matched","detuned","flip_mismatch","both"],
            "clock_POVM_normalization_error":norm(proj_sum-I),
            "relative_system_projector_max_error":maxeq,
            "relative_outcome_uniformity_max_error":float(maxprob)}

def visibility():
    rate = 1.2*I+.21*Z
    geom = .7*X+.12*Z
    e1,e2=1.3,-.3
    balanced=np.array([1,1.])/np.sqrt(2)
    eigen=np.array([1.,0])
    def loss(t,x,g):
        a,b=(expm(-1j*t*(g+e*rate)/HBAR)@x for e in (e1,e2))
        # Normalized exact states. The exterior product is stable near collinearity.
        return float(abs(a[0]*b[1]-a[1]*b[0])**2)
    c2 = ((e1-e2)/HBAR)**2 * .21**2
    c4 = ((e1-e2)/(2*HBAR**2))**2 * (2*.21*.7)**2
    sample=[{"time":t,"fluctuating_rate_div_t_squared":loss(t,balanced,geom)/t**2,
             "initial_eigenrate_div_t_fourth":loss(t,eigen,geom)/t**4,
             "protected_control":loss(t,eigen,.12*Z)} for t in [.09,.045,.0225,.01125]]
    assert abs(sample[-1]["fluctuating_rate_div_t_squared"]/c2-1)<.002
    assert abs(sample[-1]["initial_eigenrate_div_t_fourth"]/c4-1)<.002
    assert max(v["protected_control"] for v in sample)<1e-15
    return {"t2_expected_coefficient":c2,"t4_expected_coefficient":c4,"samples":sample}

def main():
    if platform.node().split('.')[0].casefold()!='accel' or os.name!='nt':
        raise SystemExit("This run is bound to the designated Windows PC ACCEL.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Available memory is below 3 GiB")
    out=Path(sys.argv[1]) if len(sys.argv)==2 else Path("matching_clocks.json")
    if len(sys.argv)>2 or out.exists():
        raise SystemExit("Pass at most one new output path.")
    wall,cpu=time.perf_counter(),time.process_time()
    result={"evidence":"numerical-evidence","host":platform.node(),
            "python":platform.python_version(),"numpy":np.__version__,
            "matching_loops":mate(),"rate_visibility":visibility(),
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "resources":{"wall_seconds":time.perf_counter()-wall,
                        "cpu_seconds":time.process_time()-cpu,
                        "peak_working_set_bytes":getattr(psutil.Process().memory_info(),"peak_wset",None)}}
    with out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print("GN24_DONE matching_clocks",result["resources"])

if __name__=="__main__":
    main()

