"""ACCEL reproduction for a variational Fourier restriction of Gowdy T^3.

The mesh below evaluates integrals. It does not define the physical modes.
The continuum formulas in reference() are used only at initialization and
readback. The evolution uses Hamilton's equations for the restricted action.
"""

from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import psutil
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import solve
from scipy.special import jv


LENGTH = 2 * np.pi
T0 = 1.0
T1 = 1.0 + np.pi / 2


class FourierGrid:
    def __init__(self, band, quadrature=385):
        if quadrature % 2 != 1 or quadrature <= 2 * band:
            raise ValueError('use odd overintegrating quadrature')
        self.band = band
        self.size = 1 + 2 * band
        self.z = LENGTH * np.arange(quadrature) / quadrature
        k = np.arange(1, band + 1)[None, :]
        phase = self.z[:, None] * k
        c, s = np.cos(phase) / np.sqrt(np.pi), np.sin(phase) / np.sqrt(np.pi)
        self.b = np.column_stack((np.full(quadrature, 1 / np.sqrt(LENGTH)),
                                  np.stack((c, s), axis=-1).reshape(quadrature, -1)))
        self.d = np.column_stack((np.zeros(quadrature),
                                  np.stack((-k * s, k * c), axis=-1).reshape(quadrature, -1)))
        self.dd = -self.b * np.repeat(np.arange(band + 1), [1] + [2] * band)**2
        self.dx = LENGTH / quadrature
        self.freq = np.arange(1, (quadrature + 1) // 2)

    def project(self, values):
        return self.dx * (self.b.T @ values)

    def q_mass(self, p_field):
        weight = np.exp(2 * p_field)
        return weight, self.dx * (self.b.T @ (weight[:, None] * self.b))

    def initial(self, t, p, q, pt, qt):
        a, b = self.project(p), self.project(q)
        _, mass = self.q_mass(self.b @ a)
        return np.concatenate((a, b, t * self.project(pt), t * mass @ self.project(qt)))

    def fields(self, t, y):
        a, b, pi_p, pi_q = y.reshape(4, self.size)
        p, q = self.b @ a, self.b @ b
        weight, mass = self.q_mass(p)
        at, bt = pi_p / t, solve(mass, pi_q / t, assume_a='pos', check_finite=False)
        pt, qt = self.b @ at, self.b @ bt
        pz, qz = self.d @ a, self.d @ b
        pzz, qzz = self.dd @ a, self.dd @ b
        pdot = t * self.project(pzz + weight * (qt**2 - qz**2))
        qdot = -t * self.dx * (self.d.T @ (weight * qz))
        return (p, q, pt, qt, pz, qz, pzz, qzz, weight, mass, at, bt, pdot, qdot)

    def rhs(self, t, y):
        *_, at, bt, pdot, qdot = self.fields(t, y)
        return np.concatenate((at, bt, pdot, qdot))

    def read(self, t, y, material=True):
        p, q, pt, qt, pz, qz, pzz, qzz, w, mass, at, bt, pdot, qdot = self.fields(t, y)
        ptt = self.b @ (pdot / t) - pt / t
        btt = solve(mass, qdot / t - self.project(2 * pt * w * qt),
                    assume_a='pos', check_finite=False) - bt / t
        qtt = self.b @ btt
        ptz, qtz = self.d @ at, self.d @ bt
        rp = t * (ptt + pt / t - pzz - w * (qt**2 - qz**2))
        rq = t * w * (qtt + qt / t - qzz + 2 * (pt * qt - pz * qz))
        defect = 2 * (rp * pz + rq * qz)
        correction = self.primitive(defect)
        ej = pt**2 + pz**2 + w * (qt**2 + qz**2)
        jj = pt * pz + w * qt * qz
        e, j = t * ej, 2 * t * jj
        ez = 2 * t * (pt * ptz + pz * pzz + w * (pz * (qt**2 + qz**2) + qt * qtz + qz * qzz))
        jt = 2 * jj + 2 * t * (ptt * pz + pt * ptz + w * (2 * pt * qt * qz + qtt * qz + qt * qtz))
        if material:
            ft, fz, ftt, ftz, fzz = material_derivatives(t, self.z)
            e += 2 * t * (ft**2 + fz**2)
            j += 4 * t * ft * fz
            ez += 4 * t * (ft * ftz + fz * fzz)
            jt += 4 * ft * fz + 4 * t * (ftt * fz + ft * ftz)
        return {
            'p': p, 'q': q, 'rp': rp, 'rq': rq, 'e': e, 'j': j, 'defect': defect,
            'correction': correction, 'delta_direct': jt - ez,
            'momentum': float(y[2 * self.size:3 * self.size] @
                              self.project(pz) + y[3 * self.size:] @ self.project(qz)),
        }

    def primitive(self, values):
        coefficients = np.fft.rfft(values)
        coefficients[0] = 0
        coefficients[1:] /= 1j * self.freq
        return np.fft.irfft(coefficients, n=len(self.z))

    def evaluate(self, values, z):
        coefficients = np.fft.rfft(values) / len(self.z)
        return (coefficients[0].real + 2 * np.real(np.exp(1j * np.asarray(z)[..., None] * self.freq) @ coefficients[1:]))


def material_derivatives(t, z):
    k, rho = 3, 0.7
    u, v = 0.025 * jv(0, k*t), 0.075 * jv(1, k*t)
    c, s = np.cos(k*z), np.sin(k*z)
    return (rho/t - v*c, -k*u*s, -rho/t**2 - (k*k*u-v/t)*c, k*v*s, -k*k*u*c)


def reference(t, z):
    k = 2
    u, v = 0.69 * jv(0, k*t), 0.69*k * jv(1, k*t)
    c, s = np.cos(k*z), np.sin(k*z)
    p = u * s
    p0, q0 = -np.log(t) - np.log(np.cosh(p)), t*v*c/k
    pt, qt = -1/t + np.tanh(p)*v*s, t*k*u*c
    geom = t*t*(k*k*u*u + v*v)/2 - t*u*v*s*s + np.log(t) + 2*np.log(np.cosh(p))
    rho, ks = 0.7, 3
    us, vs = 0.025 * jv(0, ks*t), 0.075 * jv(1, ks*t)
    cs = np.cos(ks*z)
    mat = (2*rho*rho*np.log(t) + 4*rho*us*cs + t*t*(ks*ks*us*us + vs*vs)
           - 2*t*us*vs*cs*cs)
    return p0, q0, pt, qt, geom + mat


def integrate(grid, tolerance):
    p, q, pt, qt, lam = reference(T0, grid.z)
    start = np.concatenate((grid.initial(T0, p, q, pt, qt), [np.mean(lam)]))

    def rhs(t, y):
        data = grid.read(t, y[:-1])
        return np.concatenate((grid.rhs(t, y[:-1]), [np.mean(data['e'])]))

    sol = solve_ivp(rhs, (T0, T1), start, dense_output=True, method='DOP853',
                    rtol=tolerance, atol=0.04*tolerance, max_step=0.14)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def rectangle(grid, sol):
    za, zb, ta, tb = 0.11, 0.73, 1.13, 1.77
    nodes, weights = np.polynomial.legendre.leggauss(24)
    z = (za+zb)/2 + (zb-za)*nodes/2
    time_value = (ta+tb)/2 + (tb-ta)*nodes/2
    top, bottom = (grid.read(t, sol.sol(t)[:-1])['j'] for t in (ta, tb))
    horizontal = ((zb-za)/2) * (weights @ grid.evaluate(top-bottom, z))
    accum = np.zeros(2)
    for t, weight in zip(time_value, weights):
        data = grid.read(t, sol.sol(t)[:-1])
        bare = grid.evaluate(data['e'], [za, zb])
        fixed = grid.evaluate(data['e'] + data['correction'], [za, zb])
        accum += weight * np.array([bare[1]-bare[0], fixed[1]-fixed[0]])
    bare, fixed = horizontal + (tb-ta)/2*accum
    return {'t': [ta, tb], 'z': [za, zb], 'bare': float(bare), 'corrected': float(fixed)}


def maximum(values):
    return float(np.max(np.abs(values)))


def analyze(grid, sol):
    samples = np.linspace(T0, T1, 37)
    pos, errors = np.inf, np.zeros(3)
    correction = momentum = projection = defect_mean = identity = 0.
    for t in samples:
        y = sol.sol(t)
        item = grid.read(t, y[:-1])
        p, q, _, _, lam = reference(t, grid.z)
        errors = np.maximum(errors, [maximum(item['p']-p), maximum(item['q']-q),
                            maximum(y[-1] + grid.primitive(item['j']) - lam)])
        pos = min(pos, float(np.min(item['e'] + item['correction'] - np.abs(item['j']))))
        correction = max(correction, maximum(item['correction']))
        momentum = max(momentum, abs(item['momentum']), abs(np.sum(item['j'])*grid.dx/2))
        projection = max(projection, maximum(grid.project(item['rp'])), maximum(grid.project(item['rq'])))
        defect_mean = max(defect_mean, abs(float(np.mean(item['defect']))))
        identity = max(identity, maximum(item['defect'] - item['delta_direct']))
    return {'K': grid.band, 'time_nodes': len(samples), 'physical_modes_per_field': grid.size,
            'quadrature_nodes': len(grid.z), 'rhs_calls': sol.nfev, 'P_error': float(errors[0]),
            'Q_error': float(errors[1]), 'lambda_error': float(errors[2]),
            'max_correction': correction, 'min_corrected_null_rate': pos,
            'max_total_momentum': momentum, 'max_low_residual': projection,
            'max_defect_mean': defect_mean, 'max_noether_identity_error': identity}


def counterexample():
    grid = FourierGrid(2)
    k, source_p, source_q = 2, 1.0, 0.8
    target = -T0*source_p*source_q**2*k*k/3
    rows = []
    for epsilon in [0.04, 0.02, 0.01, 0.005, 0.0025]:
        c, zero = np.cos(k*grid.z), np.zeros_like(grid.z)
        y = grid.initial(T0, epsilon*source_p*c, epsilon*source_q*c, zero, zero)
        item = grid.read(T0, y, material=False)
        value = float(item['correction'][0])
        rows.append({'epsilon': epsilon, 'corrected_e_at_origin': float(item['e'][0] + value),
                     'bare_e_at_origin': float(item['e'][0]), 'B_over_epsilon_cubed': value/epsilon**3})
    assert all(row['corrected_e_at_origin'] < 0 for row in rows)
    assert abs(rows[-1]['B_over_epsilon_cubed']/target-1) < 0.012
    return {'expected_limit': target, 'rows': rows}


def nonzero_momentum():
    grid = FourierGrid(5)
    z = grid.z
    y = grid.initial(T0, 0.15*np.cos(z), 0.17*np.cos(2*z), 0.20*np.sin(z), 0.13*np.sin(2*z))
    sol = solve_ivp(grid.rhs, (T0, 1.5), y, method='DOP853', rtol=2e-12, atol=8e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    start, end = (grid.read(t, y, material=False) for t, y in ((T0, y), (1.5, sol.y[:, -1])))
    assert abs(start['momentum']) > 0.01
    assert abs(start['momentum'] - end['momentum']) < 1e-10
    return {'Noether_charge_initial': start['momentum'], 'Noether_charge_final': end['momentum'],
            'loop_integral_initial': float(grid.dx*np.sum(start['j'])),
            'loop_integral_final': float(grid.dx*np.sum(end['j']))}


def main():
    if (platform.node().split('.')[0].casefold() != 'accel' or os.name != 'nt'):
        raise SystemExit('This research run is bound to the designated Windows PC ACCEL.')
    output = Path(sys.argv[1]) if len(sys.argv) == 2 else Path('canonical_gowdy.json')
    if len(sys.argv) > 2 or output.exists():
        raise SystemExit('Pass at most one new output path.')
    start_time = time.perf_counter()
    cpu_time = time.process_time()
    rows = []
    for band in [4, 8, 12, 16, 24, 32]:
        grid = FourierGrid(band)
        sol = integrate(grid, tolerance=2e-12)
        row = analyze(grid, sol)
        if band in (4, 12):
            row['path_rectangle'] = rectangle(grid, sol)
        rows.append(row)
    grid = FourierGrid(12, quadrature=769)
    finer = analyze(grid, integrate(grid, tolerance=4e-14))
    fine_error = max(abs(finer[key]-rows[2][key]) for key in ('P_error', 'Q_error', 'lambda_error', 'max_correction'))
    assert max(row['max_low_residual'] for row in rows) < 1e-10
    assert max(row['max_noether_identity_error'] for row in rows) < 1e-11
    assert abs(rows[0]['path_rectangle']['bare']) > 1e-6
    assert max(abs(rows[i]['path_rectangle']['corrected']) for i in (0, 2)) < 2e-9
    assert all(row['min_corrected_null_rate'] > 0 for row in rows[1:])
    assert rows[-1]['lambda_error'] < 2e-8
    assert fine_error < 2e-9
    negative = counterexample()
    obstruction = nonzero_momentum()
    rss = psutil.Process().memory_info()
    result = {'evidence': 'numerical-evidence', 'time_window': [T0, T1], 'values': rows,
              'K12_tighter_time_and_quadrature': finer, 'K12_max_change_in_reported_errors': fine_error,
              'negative_flux_control': negative, 'nonzero_momentum_control': obstruction,
              'host': platform.node(), 'python': platform.python_version(), 'numpy': np.__version__,
              'scipy': scipy.__version__, 'psutil': psutil.__version__,
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'resources': {'wall_seconds': time.perf_counter()-start_time,
                            'cpu_seconds': time.process_time()-cpu_time,
                            'peak_working_set_bytes': getattr(rss, 'peak_wset', None)}}
    with output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'result': str(output), 'K32': rows[-1], 'wall_s': result['resources']['wall_seconds']}))


if __name__ == '__main__':
    main()
