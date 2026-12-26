"""End-to-end path spectrum retaining every state of small replica models."""
from triple_cell import record, swap, np, math, norm, itertools, json, Path
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.linalg import expm


def total(levels,l):
    d=len(levels)
    block=d**3
    # No local diagonalization or projection enters this matrix.
    bare=np.array([sum(v) for v in itertools.product(levels,repeat=3)])
    eye=np.eye(block)
    ab,bc,ac=swap(d,0,1),swap(d,1,2),swap(d,0,2)
    h=np.diag(bare)+(ab+bc+ac)/3
    z=-ab
    x=(bc-ac)/math.sqrt(3.)
    n=(eye-z)/2
    b=x @ n
    gates=[expm(.53*x @ z),z,expm(-.31*x @ z)][:l-1]
    mu=.02
    kappa=.95
    size=block**(l+1)
    def op(mapping):
        r=sp.csr_matrix([[1.]])
        for site in range(l+1):
            a=mapping.get(site,eye)
            r=sp.kron(r,sp.csr_matrix(a),format='csr')
        return r
    # The last register is the data register. All the others are clocks.
    H=sp.csr_matrix((size,size))
    for site in range(l+1):
        H+=op({site:h})
    for j in range(l):
        count=2 if 0<j<l-1 else 1
        H+=op({j:n*(kappa*count-mu)})
    for j,u in enumerate(gates):
        coupling=op({j:b,j+1:b.T,l:u})
        H-=kappa*(coupling+coupling.T)
    base=(2*levels[0]+levels[1])*(l+1)
    H-=base*sp.eye(size,format='csr')
    v0=np.random.default_rng(3108+l).normal(size=size)
    e,v=eigsh(H,k=4,which='SA',tol=2e-12,ncv=34,v0=v0,maxiter=1000)
    s=np.argsort(e)
    e,v=e[s],v[:,s]
    # Analytical candidate histories only enter the comparison.
    u0=np.eye(block)[:,d**2]
    u1=np.eye(block)[:,d]
    u2=np.eye(block)[:,1]
    odd=(u0-u1)/np.sqrt(2)
    even=(u0+u1-2*u2)/np.sqrt(6)
    data=np.column_stack((odd,even))
    out=np.zeros((size,2))
    for t in range(l):
        label=np.array([1.])
        for j in range(l):
            label=np.kron(label,even if j==t else odd)
        out+=np.kron(label[:,None],data)/np.sqrt(l)
        if t<l-1:
            data=gates[t] @ data
    residual=norm(H @ out+mu*out)
    dist=norm(out-v[:,:2] @ (v[:,:2].T @ out))
    assert residual<1e-10 and dist<1e-8
    assert max(abs(e[:2]+mu))<1e-8 and abs(e[2])<1e-8
    assert norm(H @ v-v*e)<1.e-8
    return dict(replica_levels=d,sites=l,hilbert_dimension=size,matrix_nonzeros=H.nnz,
                energy_shift=base,lowest_four=e.tolist(),analytic_residual=residual,
                subspace_error=dist,eigensolve_residual=norm(H @ v-v*e),
                gap=float(e[2]-e[1]),mu=mu,kappa=kappa)


def run():
    j=json.loads(Path(__file__).with_name('schur_path.json').read_bytes())
    e=j['results']['cases'][-1]['end']['levels']
    return dict(spectra=[total(e[:2],3),total(e,2)],
                scope="two and three levels per replica, all clock sectors, one full data triple")


if __name__=="__main__":
    record(run,("schur_path.json",))
