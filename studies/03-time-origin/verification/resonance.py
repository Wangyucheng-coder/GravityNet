"""Exchange test. Configuration variables are Hadamard conjugates of energy variables.
Only one-body flips and two-body couplings are used. Energies in units with hbar=1.
"""
from paths_core import *
from scipy.linalg import eigh
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.]);I=np.eye(2);P=(I-Z)/2
def k(a,b,c):return np.kron(np.kron(a,b),c)
H3=[k(P,I,I),k(I,P,I),k(I,I,P)]
V=k(X,I,X)+k(I,X,Z)
W=k(X,I,X)+k(I,X,I)
# A number operator in the configuration basis is (I-X)/2 on each energy qubit.
def block(x,y,g,detune=0.,cancel=False):
    z=x+y+detune
    H=x*H3[0]+y*H3[1]+z*H3[2]+g*(W if cancel else V)
    U=(X+Z)/math.sqrt(2.)
    U3=k(U,U,U);config=U3@H@U3
    for i in range(8):
        for j in range(i+1,8):
            if bin(i^j).count('1')>=2:assert abs(config[i,j])<1e-13
            else:assert config[i,j]<0
    J=[1,6,4,3]
    assert np.linalg.norm(H[np.ix_(J,[i for i in range(8) if i not in J])])==0
    b=H[np.ix_(J,J)]
    vals,S=eigh(b)
    assert np.max(abs(np.sort(np.r_[vals,eigh(H[np.ix_([0,2,5,7],[0,2,5,7])],eigvals_only=True)])-eigh(H,eigvals_only=True)))<1e-12
    return vals,S
def second(x,y,op):
    # In the order |001>,|110>, via |100>,|011>.
    def amp(a,b):
        return sum(F(int(op[a,u])*int(op[u,b]),1)/d for u,d in [(4,y),(3,-y)])
    return [[amp(a,b) for b in (1,6)] for a in (1,6)]
def pair():
    out=[]
    y=1.; x=1.
    probe=np.diag([2.26,2.0,1.,3.26])
    for g in [.3,.1,.03,.01,.003,.001,.0003]:
        ev,S=block(x,y,g)
        gap=float(ev[2]-ev[1])
        target=8*g*g/(math.sqrt(y*y+8*g*g)+y)
        assert abs(gap-target)<5e-15
        c2=(1+y/(y+target))/2
        # Minimal Frobenius disturbance needed for an exactly stationary signal
        M=S.T@probe@S
        Q=S@np.diag(np.diag(M))@S.T
        assert abs(abs(M[1,2])-c2*.13)<3e-9
        assert abs(Q[0,0]-Q[1,1])<1e-8
        z0=block(x,y,g,cancel=True)[0]
        assert abs(z0[2]-z0[1])<2.e-14
        ev2,T=block(x,y,g,detune=.03)
        J=T.T@probe@T
        det=T@np.diag(np.diag(J))@T.T
        out.append([g,gap,gap/g**2,math.pi/gap,float(abs(M[1,2])),
                    float(np.linalg.norm(Q-probe,2)),float(np.linalg.norm(det-probe,2))])
    return out
def soft(E,t,D):
    # Rationalized smaller eigenvalue of D(I-|b><b|)+E Z.
    N=(1-t)/(1+t)
    return 2*(D*N*E-E*E)/(D+math.sqrt(D*D-4*D*N*E+4*E*E))
def calibrate():
    data=[]
    t=.3; delta=10.;E=1.;N=(1-t)/(1+t)
    b=np.array([1.,math.sqrt(t)])/math.sqrt(1+t)
    for n in (0,1,2,4,6,8,12,16,24,32,48):
        e=E*2.**(-n)
        q=soft(e,t,delta)
        emp=eigh(delta*(I-np.outer(b,b))+e*Z,eigvals_only=True)[0]
        assert abs(q-emp)<5.e-15
        err=abs(q/e-N)
        bound=(1-N*N)*e/(delta-2*e)
        assert err<=bound+1e-15
        data.append([n,q/e,err,bound])
    return data
def hidden():
    st,edges,adj,d=data=legal(2,1)
    H,psi,B=matrices(data);n=len(H)
    # Diagonal clock response with an extra projector on a dark antisymmetric mode.
    a=st.index(((1,1),(0,0)));b=st.index(((1,2),(0,0)))
    vec=np.zeros(n);vec[a]=1/math.sqrt(2);vec[b]=-1/math.sqrt(2)
    dark=np.zeros_like(H)
    for s in st:
        if s[0]==(1,1):
            i=st.index(s);j=st.index(((1,2),s[1]))
            v=np.eye(n)[i]-np.eye(n)[j]
            dark+=np.outer(v,v)/2
    assert np.linalg.norm(comm(H,dark))<1.e-11
    vals,S=eigh(H+13*dark)
    # Joint energy basis. A single local occupation marker couples the two sectors.
    h=S.T@H@S; p=S.T@dark@S
    assert np.max(abs(h-np.diag(np.diag(h))))<1.e-9
    D=np.diag([float(s[0]==(1,1)) for s in st])
    A=S.T@D@S;gap=np.diag(h)[:,None]-np.diag(h)[None,:]
    J=abs(A)*((np.diag(p)[:,None]-np.diag(p)[None,:])>.5)*(abs(gap)>.01)
    j,l=np.unravel_index(J.argmax(),J.shape)
    assert J[j,l]>.05
    # Difference between the clock's two readings times the resonant contact.
    amp=float(J[j,l])
    return [float(abs(gap[j,l])),amp,float(.17*amp)]
def main():
    if Path("resonance.json").exists():raise FileExistsError("Use a fresh directory")
    print("RESCHECK",os.getpid(),flush=True)
    for x,y in ((1,1),(2,3),(5,2),(8,7)):
        assert second(F(x),F(y),V)==[[0,F(2,y)],[F(2,y),0]]
        assert second(F(x),F(y),W)==[[0,0],[0,0]]
        ev,_=block(x,y,.12)
        assert abs(ev[2]-ev[1]-(math.sqrt(y*y+8*.12**2)-y))<2e-13
    save('resonance',dict(exact_rational_pairs=4,
        resonant_columns=['g','splitting','splitting/g^2','pi/splitting','cross_element','distance','distance_detuned'],
        resonant=pair(),soft_columns=['divisions','clock_rate','error','bound'],soft=calibrate(),
        old_dark_gap_coupling_defect=hidden()))
if __name__=="__main__":main()
