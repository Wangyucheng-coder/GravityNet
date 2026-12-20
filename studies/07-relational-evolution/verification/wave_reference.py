"""Reference only: two independent nonlinear vacuum polarizations, scalar
matter added through the area-gauge longitudinal constraints. No loop imports.
"""
from fd import *
from scipy.special import j0,j1
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
r=.6
amp=.14
m=2
clock=r*math.log(1.6)

def matter(z,u):
    y=m*u
    A=amp*j0(y);B=amp*j1(y)
    h=np.cos(m*z);s=np.sin(m*z)
    q=A*h
    phi=r*np.log(u)+q
    p=r-y*B*h
    grad=-m*A*s
    # The mixed r*q term enforces the spatial constraint as well.
    lam=2*(r*r*np.log(u)+2*r*q+.5*y*y*(A*A+B*B)-y*A*B*h*h)
    lt=2*(p*p/u+u*grad*grad)
    return phi,p,grad,lam,lt

def seed(z):
    return np.array([.45*np.cos(z)+.07*np.cos(3*z),.32*np.sin(2*z),0*z,0*z,0*z])
def metricdata(z,u,F,lt):
    P,Q,U,V,g=F
    f,p,grad,l,lm= matter(z,u)
    N=np.exp((l+g)/4)/u**.25
    Nlog=(lt+lm)/4-.25/u
    e=np.zeros((len(z),3,3));e[:,0,0]=N
    e[:,1,1]=np.sqrt(u)*np.exp(P/2);e[:,1,2]=Q*e[:,1,1]
    e[:,2,2]=np.sqrt(u)*np.exp(-P/2)
    de=e.copy()
    de[:,0,0]*=Nlog
    de[:,1,1]*=(.5/u+U/2);de[:,1,2]=Q*de[:,1,1]+V*e[:,1,1]
    de[:,2,2]*=(.5/u-U/2)
    gt=e.transpose(0,2,1)@de
    cov=(gt+gt.transpose(0,2,1))/(2*N[:,None,None])
    return e,cov,f,p
def setup(z):
    P,Q,U,V,g=F=seed(z)
    Pz=-.45*np.sin(z)-.21*np.sin(3*z)
    Qz=.64*np.cos(2*z)
    e,cov,phi,p=metricdata(z,1.,F,Pz*Pz+np.exp(2*P)*Qz**2)
    v=e[:,0,0]
    inv=np.linalg.inv(e)
    return [v[:,None,None]*inv,cov@inv,phi,p]

def integrate(n,steps):
    z=2*np.pi*np.arange(n)/n;dt=1/steps
    k=2*np.pi*np.fft.fftfreq(n,2*np.pi/n)
    def D(u,deg=1):
        return np.fft.ifft((1j*k)**deg*np.fft.fft(u)).real
    def rhs(t,Y):
        P,Q,U,V,g=Y;x=D(P);y=D(Q);w=np.exp(2*P)
        return np.array([U,V,D(P,2)-U/t+w*(V*V-y*y),
               D(Q,2)-V/t-2*(U*V-x*y),t*(U*U+x*x+w*(V*V+y*y))])
    Y=seed(z);history=[Y];defect=0.
    for j in range(steps):
        u=1+j*dt
        a=rhs(u,Y);b=rhs(u+dt/2,Y+dt*a/2)
        c=rhs(u+dt/2,Y+dt*b/2);d=rhs(u+dt,Y+dt*c)
        Y=Y+(dt/6)*(a+2*b+2*c+d)
        history.append(Y)
        if (j+1)%(steps//8)==0:
            P,Q,U,V,g=Y;f,p,F,l,_=matter(z,u+dt)
            err=D(g+l)-2*(u+dt)*(U*D(P)+np.exp(2*P)*V*D(Q))-4*p*F
            defect=max(defect,float(abs(err).max()))
    raw=metricdata(z,2.,Y,rhs(2.,Y)[-1])
    e,K,f,p=raw;g=e.transpose(0,2,1)@e
    # Independent clock crossings. The loop solver never sees these values.
    tt=np.array([brentq(lambda u:matter(q,u)[0]-clock,1.,2.) for q in z])
    F=CubicSpline(np.linspace(1,2,steps+1),np.array(history),axis=0)(tt)
    F=F[np.arange(n),:,np.arange(n)].T
    phi,p0,grad,l,_=matter(z,tt)
    slope=-grad*tt/p0
    assert np.max(abs(slope))<1.
    volume=(tt**.75*np.exp((F[-1]+l)/4)*np.sqrt(1-slope*slope))
    return dict(final=[g,K,f,p],slice=np.array([tt,F[0],F[1],volume]),defect=defect)
