"""Check the long-wavelength normal-deformation identity for a mobile two-to-one port."""
import hashlib
import json
from math import factorial as fact
import os
from pathlib import Path
import platform
import sys
import time

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
          "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import psutil

eye = np.eye
kron = np.kron
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
alpha = np.array([kron(kron(X, s), eye(6)) for s in (X, Y, Z)])
beta = kron(Z, eye(2))
L = 3*eye(3)-np.ones((3, 3))
bare = 2*eye(6)+.7*kron(eye(2), L)
binding = -.4*kron(X, eye(3))
mass = bare+binding
mom = np.array([.46, -.38, .22])
k1 = np.array([.19, .31, -.12])
k2 = np.array([-.28, .15, .23])


def norm(a):
    return float(np.linalg.norm(a, 2))


def comm(a, b):
    return a @ b-b @ a


def symbol(p, a, r):
    if not a:
        return p, 0.
    v = sum(2*(-1)**(j+1)*fact(r)**2*np.sin(j*a*p) /
            (j*fact(r-j)*fact(r+j)) for j in range(1, r+1))/a
    wilson = np.sum((1-np.cos(a*p))**(r+1))/a
    return v, wilson


def kinetic(p):
    return sum(x*y for x, y in zip(p, alpha))


def field(p, a, r, m):
    v, w = symbol(p, a, r)
    return kinetic(v)+kron(beta, m+w*eye(6))


def vertex(p, q, a, r, m):
    return .5*(field(p, a, r, m)+field(p+q, a, r, m))


def test_commutators(a, r, response):
    p, k, l = mom, k1, k2
    def g(x, y):
        return vertex(x, y, a, r, response)
    def h(x):
        return field(x, a, r, mass)
    both = g(p+l, k) @ g(p, l)-g(p+k, l) @ g(p, k)
    spin = comm(kinetic(k), kinetic(l))/4
    target = ((l-k) @ (p+.5*(k+l)))*eye(24)+spin
    mixed = h(p+k) @ g(p, k)-g(p, k) @ h(p)
    target0 = (k @ (p+.5*k))*eye(24)
    uniform = comm(h(p), g(p, np.zeros(3)))
    return dict(normal_normal=norm(both-target), mixed=norm(mixed-target0),
                constant_mixed=norm(uniform), omitted_spin_control=norm(both-target+spin))


def read_branches():
    # Diagonalize the entire 24-dimensional symbol, not an isolated level.
    def levels(p, f, scale_binding):
        z = f*kinetic(np.array([p, 0., 0.]))+kron(beta, f*bare+(f if scale_binding else 1.)*binding)
        return np.linalg.eigvalsh(z)[[12, 14]]
    h, f0 = .005, 1.e-4
    e = levels(0., 1., True)
    inv = (16*levels(h, 1., True)-levels(2*h, 1., True)-15*e)/(6*h*h)
    assert max(abs(e-np.array([1.6, 2.4]))) < 1e-12
    assert max(abs(e*inv-1)) < 1e-8
    rows = []
    for coupled in [True, False]:
        slope = (levels(0, 1+f0, coupled)-levels(0, 1-f0, coupled))/(2*f0)
        ratio = inv*slope
        eta = 2*(ratio[0]-ratio[1])/sum(ratio)
        assert abs(eta-(0 if coupled else .4)) < 1e-7
        rows.append(dict(binding_coupled=coupled, response=slope.tolist(),
                         acceleration_ratio=ratio.tolist(), eta_light_first=float(eta)))
    return dict(masses=e.tolist(), band_curvature=inv.tolist(), responses=rows)


def run():
    flat = test_commutators(0, 0, mass)
    skipped = test_commutators(0, 0, bare)
    assert max(flat[key] for key in ('normal_normal', 'mixed', 'constant_mixed')) < 1e-11
    assert flat['omitted_spin_control'] > .01 and skipped['normal_normal'] < 1e-11
    assert skipped['constant_mixed'] > .1 and skipped['mixed'] > .1
    lattice = []
    for r in (1, 2, 3):
        rows = []
        for a in (.5, .25, .125, .0625):
            row = test_commutators(a, r, mass)
            skip = test_commutators(a, r, bare)
            corner = symbol(np.array([np.pi/a, 0, 0]), a, r)[1]
            assert corner > 1/a and skip['mixed'] > .1
            rows.append(dict(a=a, corner_shift=float(corner),
                             both=row['normal_normal'], mixed=row['mixed'],
                             uncoupled_mixed=skip['mixed']))
        assert max(rows[-1]['both'], rows[-1]['mixed']) < max(rows[0]['both'],rows[0]['mixed'])
        lattice.append(dict(order=r, samples=rows))
    return dict(port_internal_dimension=6, symbol_dimension=24,
                masses_and_force=read_branches(), continuum=flat,
                continuum_fixed_binding=skipped, lattice=lattice)


def main():
    if os.name != 'nt' or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("Bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Use a fresh output path with assertions enabled.")
    t, c = time.perf_counter(), time.process_time()
    obj = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
               psutil=psutil.__version__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               results=run(), resources=dict(wall_seconds=time.perf_counter()-t,
               cpu_seconds=time.process_time()-c, peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_BAND_COMPLETE", obj["resources"])


if __name__ == "__main__":
    main()
