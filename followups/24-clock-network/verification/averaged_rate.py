"""Two species with different microscopic rates and a fixed total energy label."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil


def norm(a):
    return float(np.linalg.norm(a, 2))


def inner(a):
    return a.conj().T @ a


def run():
    n, total = 4, 4
    bits = list(itertools.product((0, 1), repeat=n))
    labels = [(total-2*j, j) for j in range(3)]
    states = [(c, m) for c, m in itertools.product(bits, repeat=2)
              if sum(c)+2*sum(m) == total]
    pos = {x: k for k, x in enumerate(states)}
    single = np.array([[float(sum(x) == m) for m in range(n+1)] for x in bits])
    single /= np.linalg.norm(single, axis=0)
    slots = [(bits.index(c), bits.index(m)) for c, m in states]
    sym = np.array([[single[i, a]*single[j, b] for a, b in labels] for i, j in slots])
    assert len(states) == 31 and norm(inner(sym)-np.eye(3)) < 1e-12
    # Each exchange swaps ordinary neighbouring occupancies on one layer.
    exchange = np.zeros((len(states), len(states)))
    for i, s in enumerate(states):
        for a in (0, 1):
            for p in range(n):
                new = list(s)
                u, v = p, (p+1) % n
                w = list(s[a])
                w[u], w[v] = w[v], w[u]
                new[a] = tuple(w)
                exchange[i, i] += 1
                exchange[i, pos[tuple(new)]] -= 1
    assert norm(exchange @ sym) < 1e-12
    gap = float(np.linalg.eigvalsh(exchange)[3])
    assert abs(gap-2) < 1e-12
    g0 = np.eye(2)
    z = np.diag([1., -1.])
    x = np.array([[0., 1.], [1., 0.]])
    kron = np.kron
    z1, x1, z2, x2 = kron(z, g0), kron(x, g0), kron(g0, z), kron(g0, x)
    geom = .21*x1+.13*x2+.041*z1 @ z2
    g = np.eye(4)
    a = np.array([1.12*g+.15*z1, .88*g+.11*x1,
                  1.08*g+.17*z2, .92*g-.04*x2])
    b = .6*a+.4*np.roll(a, -1, axis=0)
    mean = np.mean(a, axis=0)
    assert norm(mean-np.mean(b, axis=0)) < 1e-13
    assert min(norm(ai-bi) for ai,bi in zip(a,b)) > .02
    assert min(np.linalg.eigvalsh(a).ravel()) > .7
    assert norm(geom @ mean-mean @ geom) > .01
    ax = geom+total*mean
    cov = [sum(inner(ai-mean) for ai in q) for q in [a, b]]
    predicted = np.zeros((12, 12))
    for j, pair in enumerate(labels):
        sl = slice(4*j, 4*j+4)
        predicted[sl,sl] = sum((i+1)**2*m*(n-m)/(n*(n-1))*cov[i]
                               for i,m in enumerate(pair))
    embed = kron(sym, g)
    proj = embed @ embed.T
    identity = np.eye(len(states)*4)
    base = kron(np.eye(len(states)), ax)
    actual = np.zeros_like(base)
    for i, (c, m) in enumerate(states):
        sl = slice(4*i, 4*i+4)
        actual[sl,sl] = geom+sum(c[j]*a[j]+2*m[j]*b[j] for j in range(n))
    v = norm(actual-base)
    off = (identity-proj) @ actual @ embed
    bnorm = norm(off)
    covariance_residual = norm(inner(off)-predicted)
    compression = norm(embed.T @ actual @ embed-kron(np.eye(3), ax))
    assert covariance_residual < 1e-12 and compression < 1e-12
    assert bnorm > .05
    shift = kron(np.diag([.1*sum(m) for c, m in states]), g)
    escale = kron(np.diag([.1*l for k, l in labels]), g)
    assert norm(embed.T @ shift @ embed-escale) < 1e-12
    initial_amp = np.array([1, 1j, -1])/np.sqrt(3)
    initial_geom = np.array([1., 0., 0., 0.])
    initial = kron(initial_amp, initial_geom)
    d = len(bits)
    def read(state, theta):
        # Full phase density plus uniform readout on the nonsymmetric part.
        arr = np.zeros((d, d, 4), complex)
        for cn, (i, j) in enumerate(slots):
            arr[i, j] = state[4*cn:4*cn+4]
        p = single @ np.exp(1j*np.arange(n+1)*theta)
        selected = np.einsum("i,ijk->jk", p, arr)
        rest = np.einsum("ki,ijg->kjg", np.eye(d)-single @ single.T, arr)
        return (selected @ selected.conj().T+
                np.einsum("ijg,ikg->jk", rest, rest.conj()))
    def evolve(h, t):
        e, u = np.linalg.eigh(h)
        return (u*np.exp(-1j*t*e)) @ u.T
    def dist(rho, vec):
        return float(.5*sum(abs(np.linalg.eigvalsh(rho-np.outer(vec, vec.conj())))))
    def measure(j, unequal, t=8.):
        target = kron(np.eye(3), ax)+unequal*escale
        h = actual+j*kron(exchange, g)+unequal*shift
        ev = np.linalg.eigvalsh(target)
        separation = float(j*gap-ev[-1]+ev[0]-v)
        bound = (2*bnorm+t*bnorm**2)/separation if separation > 0 else None
        evolved = evolve(h, t) @ embed
        err = norm(evolved-embed @ evolve(target, t))
        if bound is not None:
            assert err < bound+1e-12
        state = evolved @ initial
        rho = read(state, 0.)
        cov_err, norm_err = 0., 0.
        for phase in np.arange(17)*2*np.pi/17:
            measured = read(state, phase)
            ph = np.exp(-2j*phase*np.array([sum(x) for x in bits]))
            cov_err = max(cov_err, norm(measured-ph[:, None]*rho*ph.conj()[None, :]))
            norm_err = max(norm_err, float(abs(np.trace(measured)-1)))
        true_ideal = single[:, :3] @ (initial_amp*np.exp(-1j*.1*unequal*t*np.arange(3)))
        common = single[:, :3] @ initial_amp
        tracking = dist(rho, true_ideal)
        assert max(norm_err, cov_err) < 1e-11
        assert tracking <= err+1e-10
        return dict(J=j, unequal_mean=bool(unequal), duration=t,
                    separated_by=separation, state_bound=bound,
                    restricted_propagator_error=err,
                    readout_covariance_error=cov_err, phase_density_error=norm_err,
                    distance_to_own_effective_state=tracking,
                    distance_to_common_state=dist(rho, common),
                    limiting_distance_to_common=float(np.sqrt(max(
                        0., 1-abs(np.vdot(true_ideal, common))**2))) if unequal else 0.)
    runs = [measure(j, different) for different in (0, 1) for j in (0., 4., 20., 100.)]
    assert runs[0]['distance_to_common_state'] > .01
    assert runs[3]['distance_to_common_state'] < .01
    assert runs[7]['distance_to_common_state'] > .35
    return dict(number_pairs=labels, clock_sites=n, matter_sites=n, full_dimension=d*d*4,
                shell_dimension=len(states)*4, exchange_gap=gap,
                local_mismatch_min=min(norm(ai-bi) for ai,bi in zip(a,b)),
                geometry_mean_commutator=norm(geom @ mean-mean @ geom),
                mean_mismatch=norm(np.mean(b,axis=0)-mean),
                mismatch_norm=v, leakage_generator_norm=bnorm,
                leakage_formula_error=covariance_residual,
                compression_error=compression, samples=runs)


def main():
    if os.name != "nt" or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("This evidence run is bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Run with assertions and one fresh result path.")
    t, c = time.perf_counter(), time.process_time()
    obj = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
               psutil=psutil.__version__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               results=run(), resources=dict(wall_seconds=time.perf_counter()-t,
               cpu_seconds=time.process_time()-c, peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_COMMON_COMPLETE", obj["resources"])


if __name__ == "__main__":
    main()
