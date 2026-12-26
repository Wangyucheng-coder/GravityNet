"""ACCEL test of the finite Gowdy operator identities.

This check retains the sine and cosine of wavenumber one in both target
coordinates, with a total oscillator-excitation cutoff of two. It compares
direct position-space quadrature with the exact finite rotation representation.
"""

import hashlib
import itertools
import json
import os
from pathlib import Path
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


LENGTH = 2 * np.pi
HBAR = 0.35
MAX_EXCITATION = 2
T0, T1 = 1.0, 1.8


def rotation_generator(occupations):
    index = {occ: i for i, occ in enumerate(occupations)}
    j = np.zeros((len(index), len(index)), dtype=complex)
    for i, occ in enumerate(occupations):
        for c, s in [(0, 1), (2, 3)]:
            for lower, raise_, sign in [(c, s, -1), (s, c, 1)]:
                if occ[lower]:
                    new = list(occ)
                    new[lower] -= 1
                    new[raise_] += 1
                    j[index[tuple(new)], i] += sign * 1j * HBAR * np.sqrt(occ[lower] * (occ[raise_] + 1))
    return j


def spatial_basis(z):
    return np.stack((np.cos(z), np.sin(z)), axis=-1) / np.sqrt(np.pi)


class MatrixQuadrature:
    def __init__(self, occupations, order_p, order_z):
        # The dependence on the Q coefficients in integrands is a polynomial
        # of degree at most six per variable, so four-point Hermite is exact there.
        xp, wp = np.polynomial.hermite.hermgauss(order_p)
        xq, wq = np.polynomial.hermite.hermgauss(4)
        coordinates = np.meshgrid(xp, xp, xq, xq, indexing='ij')
        self.x = np.stack([a.reshape(-1) for a in coordinates], axis=1)
        weights = np.meshgrid(wp, wp, wq, wq, indexing='ij')
        self.weights = np.prod(np.stack(weights, axis=-1), axis=-1).reshape(-1) / np.pi**2
        Hermite = np.stack((np.ones_like(self.x), np.sqrt(2) * self.x,
                            (2*self.x**2-1)/np.sqrt(2)), axis=-1)
        derivative = np.stack((np.zeros_like(self.x), np.full_like(self.x, np.sqrt(2)),
                               2*np.sqrt(2)*self.x), axis=-1) - self.x[..., None]*Hermite
        self.psi = np.empty((len(self.x), len(occupations)))
        self.p = np.empty((len(self.x), 4, len(occupations)), dtype=complex)
        for m, occupation in enumerate(occupations):
            values = np.column_stack([Hermite[:, j, n] for j, n in enumerate(occupation)])
            self.psi[:, m] = np.prod(values, axis=1)
            for j in range(4):
                other = [index for index in range(4) if index != j]
                self.p[:, j, m] = -1j*HBAR*derivative[:, j, occupation[j]]*np.prod(values[:, other], axis=1)
        z = LENGTH * np.arange(order_z) / order_z
        modes = spatial_basis(z)
        p_only = np.column_stack([g.reshape(-1) for g in np.meshgrid(xp, xp, indexing='ij')])
        w = np.exp(2 * (p_only @ modes.T))
        mass = (LENGTH / order_z) * np.einsum('zi,az,zj->aij', modes, w, modes, optimize=True)
        inv = np.repeat(np.linalg.inv(mass), repeats=16, axis=0)
        self.a = np.einsum('aij,ajb->aib', inv, self.p[:, 2:, :], optimize=True)

    def matrix(self, a, b, weights):
        return a.conj().T @ (weights[:, None] * b)

    def densities(self, z):
        mode, derivative = spatial_basis(z), spatial_basis(z+np.pi/2)
        p, dp, dq = self.x[:, :2] @ mode, self.x[:, :2] @ derivative, self.x[:, 2:] @ derivative
        q_weight = self.weights * np.exp(2*p)
        pv = np.einsum('j,ajb->ab', mode, self.p[:, :2, :], optimize=True)
        qv = np.einsum('j,ajb->ab', mode, self.a, optimize=True)
        pg = dp[:, None]*self.psi
        qg = dq[:, None]*self.psi
        t = self.matrix(pv, pv, self.weights) + self.matrix(qv, qv, q_weight)
        v = self.matrix(pg, pg, self.weights) + self.matrix(qg, qg, q_weight)
        mixed = self.matrix(pv, pg, self.weights) + self.matrix(qv, qg, q_weight)
        return t, v, mixed + mixed.conj().T


def maxentry(matrix):
    return float(np.max(np.abs(matrix)))


def opnorm(matrix):
    return float(np.max(np.abs(np.linalg.eigvalsh(matrix))))


def commutator(a, b):
    return a @ b - b @ a


def run():
    occupations = [a for a in itertools.product(range(MAX_EXCITATION+1), repeat=4)
                   if sum(a) <= MAX_EXCITATION]
    j_total = rotation_generator(occupations)
    values, rotation = np.linalg.eigh(j_total / HBAR)
    charges = np.rint(values).astype(int)
    assert maxentry(charges-values) < 1e-12
    difference = charges[:, None] - charges[None, :]
    off = difference != 0

    def basis(matrix):
        return rotation.conj().T @ matrix @ rotation

    def rotate(matrix, z):
        return np.exp(1j*difference*z)*matrix

    quad = MatrixQuadrature(occupations, order_p=24, order_z=97)
    raw = quad.densities(0.)
    compare_z = 0.37
    alternate = quad.densities(compare_z)
    coarse = MatrixQuadrature(occupations, order_p=18, order_z=65).densities(0.)
    convergence = max(maxentry(a-b) for a, b in zip(raw, coarse))
    covariance = max(maxentry(basis(a)-rotate(basis(b), compare_z)) for a, b in zip(alternate, raw))
    kinetic, potential, j_raw = map(basis, raw)
    jdiag = np.diag(charges*HBAR)
    j0 = np.where(off, 0., j_raw)
    charge_identity = maxentry(LENGTH*j0 - 2*jdiag)
    kt, vt = LENGTH/2*np.where(off, 0., kinetic), LENGTH/2*np.where(off, 0., potential)
    # Keep the independently measured quadrature error above. Use the proved
    # integral identity for the exact constant Fourier coefficient. In a
    # degenerate charge block a tiny quadrature error need not commute with H.
    uncorrected_zero_block = maxentry(commutator(kt/T0 + T0*vt, j0))
    j = np.where(off, j_raw, 2*jdiag/LENGTH)

    def cpart(h, density):
        corrected = np.zeros_like(j)
        np.divide(commutator(h,j), HBAR*difference, out=corrected, where=off)
        corrected[off] -= density[off]
        return corrected

    bt, bv = cpart(kt, kinetic), cpart(vt, potential)
    threshold_p_over_l = np.sqrt(2*(opnorm(bt) + T1**2*opnorm(bv)))
    p_over_l = 1.03*threshold_p_over_l
    identity = np.eye(len(charges))

    def einstant(t):
        return kinetic/t + t*potential

    def hinstant(t):
        return kt/t + t*vt

    def correction(t):
        return bt/t + t*bv

    sizes = {'T_correction_norm': opnorm(bt), 'V_correction_norm': opnorm(bv)}
    min_bare = np.inf
    min_corrected = np.inf
    min_clocked = np.inf
    balance = conservation = 0.
    for t in np.linspace(T0, T1, 11):
        e, h, b = einstant(t), hinstant(t), correction(t)
        balance = max(balance, maxentry(1j*difference*(e+b) - 1j/HBAR*commutator(h, j)))
        conservation = max(conservation, maxentry(commutator(h, jdiag)))
        for sign in (-1, 1):
            min_bare = min(min_bare, float(np.linalg.eigvalsh(e+sign*j_raw)[0]))
            min_corrected = min(min_corrected, float(np.linalg.eigvalsh(e+sign*j+b)[0]))
            min_clocked = min(min_clocked, float(np.linalg.eigvalsh(e+sign*j+b+p_over_l**2/(2*t)*identity)[0]))

    def rhs(t, y):
        return (-1j/HBAR*hinstant(t) @ y.reshape(identity.shape)).reshape(-1)

    sol = solve_ivp(rhs, (T0,T1), identity.astype(complex).reshape(-1), method='DOP853',
                    dense_output=True, rtol=2e-12, atol=5e-14, max_step=0.07)
    if not sol.success:
        raise RuntimeError(sol.message)
    terminal = sol.y[:, -1].reshape(identity.shape)

    za, zb, ta, tb = 0.13, 0.81, 1.08, 1.71
    nodes, weights = np.polynomial.legendre.leggauss(30)

    def evolved(matrix,t):
        u = sol.sol(t).reshape(identity.shape)
        return u.conj().T @ matrix @ u

    vertical_bare = np.zeros(identity.shape,dtype=complex)
    vertical_corrected = np.zeros_like(vertical_bare)
    horizontal = np.zeros_like(vertical_bare)
    for node, weight in zip(nodes,weights):
        z = (za+zb)/2 + (zb-za)*node/2
        t = (ta+tb)/2 + (tb-ta)*node/2
        current = rotate(j,z)
        horizontal += weight*(zb-za)/2*(evolved(current,ta)-evolved(current,tb))
        e, b = einstant(t), correction(t)
        vertical_bare += weight*(tb-ta)/2*evolved(rotate(e,zb)-rotate(e,za),t)
        vertical_corrected += weight*(tb-ta)/2*evolved(rotate(e+b,zb)-rotate(e+b,za),t)

    bare_path = maxentry(horizontal+vertical_bare)
    fixed_path = maxentry(horizontal+vertical_corrected)
    assert max(covariance, convergence, charge_identity) < 0.002
    if not (balance < 1e-10 and conservation < 1e-12):
        raise AssertionError({'balance': balance, 'conservation': conservation,
                              'min_bare': min_bare, 'min_corrected': min_corrected,
                              'min_clocked': min_clocked, 'sizes': sizes})
    assert min_bare > -1e-9 and min_clocked > 0
    assert max(sizes.values()) > 0.0001
    assert bare_path > 1e-5 and fixed_path < 1e-8
    assert maxentry(terminal.conj().T@terminal-identity) < 1e-9
    return {'basis_dimension': len(charges), 'charges': charges.tolist(), 'hbar': HBAR,
            'time_interval': [T0,T1], 'quadratures_P_z': [[18,65], [24,97]],
            'quadrature_change': convergence, 'rotated_vs_direct_at_z_0_37': covariance,
            'integrated_j_minus_2J': charge_identity, 'heisenberg_balance_max': balance,
            'unreplaced_zero_block_commutator_at_start': uncorrected_zero_block,
            'hamiltonian_J_commutator_max': conservation,
            'unitarity_error_terminal': maxentry(terminal.conj().T@terminal-identity),
            'unitary_J_commutator_terminal': maxentry(commutator(terminal,jdiag)),
            'raw_path_matrix_max': bare_path, 'corrected_path_matrix_max': fixed_path,
            'raw_null_min_eigenvalue': min_bare, 'corrected_null_min_eigenvalue': min_corrected,
            'clocked_null_min_eigenvalue': min_clocked, 'clock_threshold_p_over_L': threshold_p_over_l,
            'tested_clock_p_over_L': p_over_l, **sizes}


def main():
    if platform.node().split('.')[0].casefold() != 'accel' or os.name != 'nt':
        raise SystemExit('This research run is bound to the designated Windows PC ACCEL.')
    output = Path(sys.argv[1]) if len(sys.argv) == 2 else Path('translation_quantum.json')
    if len(sys.argv) > 2 or output.exists():
        raise SystemExit('Pass at most one new output path.')
    wall, cpu = time.perf_counter(), time.process_time()
    result = run()
    result.update({'evidence': 'numerical-evidence', 'host': platform.node(),
                   'python': platform.python_version(), 'numpy': np.__version__,
                   'scipy': scipy.__version__, 'psutil': psutil.__version__,
                   'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'resources': {'wall_seconds': time.perf_counter() - wall,
                                 'cpu_seconds': time.process_time() - cpu,
                                 'peak_working_set_bytes': getattr(psutil.Process().memory_info(), 'peak_wset', None)}})
    with output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
