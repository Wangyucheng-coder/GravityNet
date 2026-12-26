"""Proper-length endpoint effects from a positive, noncommuting ruler.

This verifies finite matrices. It does not take a cutoff or semiclassical limit.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from translation_quantum import (MatrixQuadrature, rotation_generator, HBAR,
                                 LENGTH, MAX_EXCITATION, T0)

def herm(a):
    return (a + a.conj().T) / 2

def norm(a):
    return float(np.linalg.norm(a, 2))

def spectral_fn(a, func):
    x, v = np.linalg.eigh(herm(a))
    return (v * func(x)) @ v.conj().T

def source_gowdy(target_t=1.65, p_over_l=0.9):
    occ = [a for a in itertools.product(range(MAX_EXCITATION+1), repeat=4)
           if sum(a) <= MAX_EXCITATION]
    ch, rot = np.linalg.eigh(rotation_generator(occ) / HBAR)
    ch = np.rint(ch).astype(int)
    diff = ch[:, None] - ch[None, :]
    nz = diff != 0

    def one_model(p_order, z_order):
        quad = MatrixQuadrature(occ, p_order, z_order)
        e_kin, e_pot, j = [herm(rot.conj().T @ a @ rot) for a in quad.densities(0.)]
        k = LENGTH * np.where(nz, 0, e_kin) / 2
        v = LENGTH * np.where(nz, 0, e_pot) / 2
        shape = k.shape
        d2 = k.size
        ident = np.eye(shape[0])
        def derivative(t, state):
            w = state[:d2].reshape(shape)
            h = k/t + t*v
            wl = -1j/HBAR * h @ w
            el = (2/LENGTH) * w.conj().T @ h @ w + p_over_l**2/(2*t)*ident
            return np.r_[wl.reshape(-1), el.reshape(-1)]

        sol = solve_ivp(derivative, (T0, target_t),
                        np.r_[ident.reshape(-1), np.zeros(d2)].astype(complex),
                        method="DOP853", atol=2e-13, rtol=2e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        endpoint = sol.y[:, -1]
        w = endpoint[:d2].reshape(shape)
        jh = w.conj().T @ j @ w
        primitive = np.divide(jh, 1j*diff, out=np.zeros_like(jh), where=nz)
        lam0 = herm(endpoint[d2:].reshape(shape) + primitive)
        ruler0 = target_t**(-0.25) * spectral_fn(lam0, lambda x: np.exp(x/4))
        return ruler0, lam0, norm(w.conj().T@w-ident)

    a, lam, unit = one_model(24, 97)
    b, _, _ = one_model(18, 65)
    return a, ch, {"area_time": target_t, "clock_momentum_over_L": p_over_l,
                  "initial_longitudinal_mean": 0.0,
                  "ruler_quadrature_change": norm(a-b), "unitarity_error": unit,
                  "max_lambda_matrix_norm": norm(lam),
                  "clock_momentum_treatment": "one p-label in its direct-integral fiber"}

class Ruler:
    def __init__(self, r0, charges):
        self.r0 = herm(r0)
        self.charges = np.asarray(charges, dtype=int)
        self.n = len(charges)
        self.diff = self.charges[:, None] - self.charges[None, :]
        self.I = np.eye(self.n)
        self.min_r, self.max_r = np.linalg.eigvalsh(self.r0)[[0,-1]]
        assert self.min_r > 0

    def rotate(self, matrix, origin):
        return np.exp(1j*self.diff*origin) * matrix

    def density(self, s):
        return self.rotate(self.r0, s)

    def arc(self, s):
        x = np.empty(self.diff.shape, dtype=complex)
        different = self.diff != 0
        np.divide(np.expm1(1j*self.diff*s), 1j*self.diff, out=x, where=different)
        x[~different] = s
        return herm(self.r0*x)

    def roots(self, ell):
        assert 0 < ell < self.min_r * LENGTH
        def locate(k):
            return brentq(lambda s: np.linalg.eigvalsh(self.arc(s))[k]-ell,
                          0, LENGTH, xtol=1e-13)
        return np.sort([locate(k) for k in range(self.n)])

    def sharp(self, ell):
        roots = self.roots(ell)
        groups = np.split(roots, np.flatnonzero(np.diff(roots) > 1e-8)+1)
        s = [float(np.mean(x)) for x in groups]
        raw = []
        for loc, group in zip(s, groups):
            values, v = np.linalg.eigh(self.arc(loc))
            ix = np.argsort(np.abs(values-ell))[:len(group)]
            assert np.max(np.abs(values[ix]-ell)) < 5e-8
            raw.append(v[:, ix] @ v[:, ix].conj().T)
        frame = herm(sum(raw))
        inv = spectral_fn(frame, lambda a: a**(-0.5))
        es = [herm(inv @ p @ inv) for p in raw]
        return s, raw, frame, es

    def mollified(self, ell, sigma, order):
        lo, hi = self.roots(ell-sigma), self.roots(ell+sigma)
        edges = np.unique(np.r_[0., lo, hi, LENGTH])
        x, w = np.polynomial.legendre.leggauss(order)
        b = np.zeros(self.r0.shape, complex)
        moment = np.zeros_like(b)
        raw_min = float("inf")
        count = 0
        for a, c in zip(edges[:-1], edges[1:]):
            if c-a < 1e-12 or not np.any((lo < (a+c)/2) & ((a+c)/2 < hi)):
                continue
            for ss, weight in zip((a+c)/2+(c-a)*x/2, (c-a)*w/2):
                big = spectral_fn(self.arc(ss), lambda ev:
                                  np.sqrt(15/(16*sigma))*np.maximum(
                                      1-((ev-ell)/sigma)**2,0))
                g = herm(big @ self.density(ss) @ big)
                raw_min = min(raw_min, float(np.linalg.eigvalsh(g)[0]))
                b += weight * g
                moment += weight*ss*g
                count += 1
        inv = spectral_fn(herm(b), lambda a: a**(-0.5))
        return herm(b), herm(inv @ moment @ inv), norm(inv @ b @ inv-self.I), raw_min, count

def measure(r0, ch, ell=None):
    ruler = Ruler(r0, ch)
    if ell is None:
        ell = float(0.44 * ruler.min_r * LENGTH)
    ss, raw, frame, es = ruler.sharp(ell)
    moment0 = sum(s*p for s,p in zip(ss,es))
    cumul_antipositivity = 0.
    for j in range(len(ss)-1):
        ia, ib = (2*ss[j]+ss[j+1])/3, (ss[j]+2*ss[j+1])/3
        a, b = [spectral_fn(ruler.arc(loc), lambda y: (y >= ell).astype(float))
                for loc in (ia,ib)]
        cumul_antipositivity = min(cumul_antipositivity, float(np.linalg.eigvalsh(herm(b-a))[0]))
    sigma = [ell*r for r in (0.12, 0.03, 0.006, 0.0015)]
    smooth = []
    for width in sigma:
        b, m, polar, lowest, count = ruler.mollified(ell, width, 24)
        alt_b, alt_m, _, _, _ = ruler.mollified(ell, width, 12)
        smooth.append({"width": width, "node_count": count, "frame_from_sharp_op_error":norm(b-frame),
                       "normalized_moment_from_sharp_op_error": norm(m-moment0),
                       "frame_min_eigenvalue": float(np.linalg.eigvalsh(b)[0]),
                       "raw_effect_sampled_min_eigenvalue": lowest,
                       "normalization_op_error": polar,
                       "quadrature_change_frame": norm(b-alt_b),
                       "quadrature_change_moment": norm(m-alt_m)})
    origin = 0.37
    other = Ruler(ruler.rotate(r0,origin),ch)
    _, _, _, es_other = other.sharp(ell)
    covariance = max(norm(a-ruler.rotate(b,origin)) for a,b in zip(es_other,es))
    mb, mm, _,_,_ = ruler.mollified(ell,sigma[1],24)
    ob, om, _,_,_ = other.mollified(ell,sigma[1],24)
    c2 = max(norm(ruler.rotate(mb,origin)-ob),norm(ruler.rotate(mm,origin)-om))
    d = float(np.trace(r0).real / ruler.n)
    j_bar = np.where(ruler.diff == 0,moment0,0.)
    summary = {"dimension": ruler.n, "length_target":ell,
               "ruler_density_bounds": [float(ruler.min_r),float(ruler.max_r)],
               "crossing_offsets": ss,
               "sharp_frame_min_eigenvalue": float(np.linalg.eigvalsh(frame)[0]),
               "sharp_normalization_op_error":norm(sum(es)-ruler.I),
               "sharp_idempotence_op_error":max(norm(p@p-p) for p in es),
               "sharp_orthogonality_op_error":max((norm(p@q) for i,p in enumerate(es)
                                                   for q in es[:i]),default=0.),
               "selected_naive_cumulative_difference_min_eigenvalue":cumul_antipositivity,
               "bare_projector_sum_minus_I":norm(sum(raw)-ruler.I),
               "sharp_covariance_error": covariance, "smooth_covariance_error":c2,
               "relative_readout_zero_charge_dimension":int(np.count_nonzero(ruler.charges==0)),
               "relative_zero_charge_moment_eigenvalues":np.linalg.eigvalsh(
                   j_bar[np.ix_(ruler.charges==0,ruler.charges==0)]).tolist(),
               "sharp_moment_vs_constant_density_distance_opnorm":norm(moment0-(ell/d)*ruler.I),
               "mollified": smooth}
    assert max(summary["sharp_normalization_op_error"],summary["sharp_idempotence_op_error"],
               summary["sharp_orthogonality_op_error"],covariance,c2) < 1e-7
    assert smooth[-1]["normalized_moment_from_sharp_op_error"] < 5e-3
    assert min(a["frame_min_eigenvalue"] for a in smooth) > 1e-4
    assert min(a["raw_effect_sampled_min_eigenvalue"] for a in smooth) > -5e-9
    return summary

def main():
    if platform.node().split('.')[0].casefold() != 'accel' or os.name != 'nt':
        raise SystemExit('This run is bound to the designated Windows PC ACCEL.')
    if psutil.virtual_memory().available < 3 * 1024**3:
        raise RuntimeError('ACCEL available memory is below the preflight threshold')
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else Path('proper_length.json')
    if len(sys.argv) > 2 or out.exists():
        raise SystemExit('Pass one new output path only.')
    wall, cpu = time.perf_counter(), time.process_time()
    comm = measure(np.diag([.6,1.4]), [1,0], 1.6)
    noncomm = measure(np.array([[1., .42],[.42,1.]]), [1,0], 1.6)
    ruler, ch, info = source_gowdy()
    actual = measure(ruler, ch)
    assert abs(comm["selected_naive_cumulative_difference_min_eigenvalue"]) < 1e-12
    assert np.allclose(comm["crossing_offsets"], np.sort(1.6/np.array([.6,1.4])),atol=2e-12)
    assert noncomm["selected_naive_cumulative_difference_min_eigenvalue"] < -.05
    assert actual["sharp_moment_vs_constant_density_distance_opnorm"] > 1e-3

    source = Path(__file__).with_name("translation_quantum.py")
    result = {"evidence":"numerical-evidence","host":platform.node(),
              "python":platform.python_version(),"numpy":np.__version__,
              "commuting_control":comm,"rotating_two_level":noncomm,
              "gowdy":{"source_setup":info,**actual},
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "resources":{"wall_seconds":time.perf_counter()-wall,
                           "cpu_seconds":time.process_time()-cpu,
                           "peak_working_set_bytes":getattr(psutil.Process().memory_info(),"peak_wset",None)}}
    with out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print("GN24_DONE proper_length", result["resources"])

if __name__ == "__main__":
    main()

