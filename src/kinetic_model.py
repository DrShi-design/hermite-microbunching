import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_hermitenorm
from scipy.linalg import solveh_banded, eigh
from radial_spectrum import uniform_spectrum, uniform_moments

def spectrum(chi=1., wall=1.2, modes=96):
    vals, w, nxt, tail = uniform_spectrum(chi, wall, modes)
    mu, var = uniform_moments(chi, wall)
    return vals/mu, w, dict(mu=mu, variance=var/mu**2,
                           next_eigenvalue=nxt/mu, omitted_mass=tail)

def finite_volume_spectrum(chi=1., wall=1.2, cells=480):
    dr=wall/cells; edge=np.arange(cells+1)*dr
    mass=edge[1:]**2-edge[:-1]**2
    nb=int(round(1/dr))
    assert abs(nb*dr-1)<1e-12
    faces=2*edge[1:-1]/dr
    diag=chi*chi*mass
    diag[:-1]+=faces;diag[1:]+=faces;diag[-1]+=4*wall/dr
    off=-faces/np.sqrt(mass[:-1]*mass[1:])
    band=np.zeros((2,cells));band[1]=diag/mass;band[0,1:]=off
    inv=solveh_banded(band,np.eye(cells))
    mat=chi*chi*inv[:nb,:nb]
    e0=np.sqrt(mass[:nb]);mu=e0@mat@e0
    ev,v=eigh(mat); order=np.argsort(ev)[::-1]
    return ev[order]/uniform_moments(chi,wall)[0],(e0@v[:,order])**2,mu

def volterra(lam, weights, q, theta):
    t=np.asarray(theta); dt=t[1]-t[0]
    phi=np.exp(-.5*(q*t)**2); kernel=t*phi
    a=np.empty((len(t),len(lam))); a[0]=1.
    for j in range(1,len(t)):
        history=kernel[j-1:0:-1]@a[1:j]
        a[j]=phi[j]-dt*lam*(history+.5*kernel[j])
    mean=a@weights; force=a@(weights*lam)
    kp=(1-(q*t)**2)*phi
    deriv=-q*q*t*phi-dt*(np.convolve(force,kp)[:len(t)]
                              -.5*force[0]*kp-.5*force)
    return a,mean,deriv,force

def readout(t, force, q, d):
    d=np.atleast_1d(d); z=t[-1]-t[:,None]+d[None,:]
    return np.exp(-.5*(q*(t[-1]+d))**2)-np.trapezoid(
        z*np.exp(-.5*(q*z)**2)*force[:,None],t,axis=0)

def hermite_state(lam, weights, q, theta, order=192):
    if q<=0: raise ValueError('Use analytic cold limit for q=0')
    hbar=np.zeros(order,complex); potential=0.; low0=0.; low1=0.
    totalnorm=0.; states=[]
    for l,w in zip(lam,weights):
        off=q*np.sqrt(np.arange(1,order,dtype=float));off[0]=np.sqrt(q*q+l)
        ev,v=eigh_tridiagonal(np.zeros(order),off)
        scale=np.sqrt(1+l/q**2)
        h=scale*(v@(np.exp(-1j*ev*theta)*v[0]))
        h[0]/=scale
        hbar+=w*h; potential+=w*l*abs(h[0])**2/q**2
        low0+=w*abs(h[0])**2;low1+=w*abs(h[1])**2
        totalnorm+=w*np.vdot(h,h).real
        states.append(h)
    energy=totalnorm+potential
    tailnorm=max(0.,totalnorm-low0-low1)
    return hbar,dict(energy=energy,initial_energy=1+np.dot(lam,weights)/q**2,
                     tailnorm=tailnorm,projected_tailnorm=float(np.vdot(hbar[2:],hbar[2:]).real)),np.array(states)

def hermite_readout(h, q, d, retained=None):
    x=q*np.atleast_1d(d); order=len(h) if retained is None else retained
    basis=np.empty((order,len(x)),complex);basis[0]=np.exp(-.5*x*x)
    for m in range(1,order):basis[m]=basis[m-1]*(-1j*x)/np.sqrt(m)
    return (h[:order]@basis).real

def direct_velocity(lam, weights, q, theta, d, nv=96, steps=1600):
    v,w=roots_hermitenorm(nv);w=w/np.sqrt(2*np.pi); u=q*v
    g=np.ones((len(lam),nv),complex);dt=theta/steps
    def rhs(x):
        density=x@w
        return -1j*u*x-1j*(lam*density)[:,None]*v[None,:]/q
    for _ in range(steps):
        k1=rhs(g); k2=rhs(g+.5*dt*k1);k3=rhs(g+.5*dt*k2);k4=rhs(g+dt*k3)
        g+=dt*(k1+2*k2+2*k3+k4)/6
    mean=weights@g
    out=(mean[None,:]*np.exp(-1j*np.atleast_1d(d)[:,None]*u)*w).sum(axis=1)
    return out.real,g
