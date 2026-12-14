from pathlib import Path
import numpy as np,json
from scipy.linalg import eigh_tridiagonal
from scipy.special import jv,iv,kv,eval_hermitenorm,gammaln
from scipy.integrate import cumulative_trapezoid
from kinetic_model import *
R=Path(__file__).resolve().parents[1];D=R/'data'
lam,w,meta=spectrum(modes=128);mu=meta['mu']
nu=np.sqrt(1/(lam[:-1]*mu)-1)
norm=np.sqrt(jv(0,nu)**2+jv(1,nu)**2)
co=2*jv(1,nu)/(nu*norm)
assert max(abs(co*co-w[:-1]))<1e-12
r=np.linspace(0,1,241)
phi=jv(0,nu[:,None]*r[None,:])/norm[:,None]
radbasis=co[:,None]*phi
remainder=1-radbasis.sum(axis=0)
def modal_history(q,theta,order=192):
 a=[]
 for l in lam[:-1]:
  off=q*np.sqrt(np.arange(1,order,dtype=float));off[0]=np.sqrt(q*q+l)
  ev,v=eigh_tridiagonal(np.zeros(order),off)
  a.append(np.cos(theta[:,None]*ev[None,:])@(v[0]**2))
 return np.array(a).T
def local_state(q,theta,d):
 h,m,hl=hermite_state(lam,w,q,theta,256)
 modalB=np.array([hermite_readout(x,q,[d])[0] for x in hl[:-1]])
 A=hl[:-1,0].real@radbasis+remainder*np.exp(-.5*(q*theta)**2)
 field=(lam[:-1]*hl[:-1,0].real)@radbasis
 B=modalB@radbasis+remainder*np.exp(-.5*(q*(theta+d))**2)
 return A,field,B,h,hl,m
theta=np.linspace(0,6,1201);q=.8
am=modal_history(q,theta)
A=am@radbasis+np.exp(-.5*(q*theta)**2)[:,None]*remainder
field=(am*lam[:-1][None,:])@radbasis
Al,fl,Bl,h,hl,m=local_state(.8,6.,-6.55)
assert max(abs(Al-A[-1]))<1e-12
v=np.linspace(-4.5,4.5,451);psi=np.linspace(0,2*np.pi,361)
def energy_distribution(h,n=100):
 return sum(h[j]*eval_hermitenorm(j,v)*np.exp(-.5*gammaln(j+1)) for j in range(n))*np.exp(-v*v/2)/np.sqrt(2*np.pi)
hv=energy_distribution(h)
before=np.real(hv[:,None]*np.exp(1j*psi)[None,:])
after=np.real((hv*np.exp(-1j*.8*(-6.55)*v))[:,None]*np.exp(1j*psi)[None,:])
power=np.empty((121,64))
for j,tt in enumerate(theta[::10]):power[j]=abs(hermite_state(lam,w,.8,float(tt),192)[0][:64])**2
rp=np.linspace(0,1.2,289);Q=kv(0,1.2)/iv(0,1.2)
from radial_spectrum import uniform_field
entrance=np.where(rp<=1,uniform_field(1,1.2,rp),iv(1,1)*(kv(0,np.maximum(rp,1e-10))-Q*iv(0,rp)))/mu
np.savez_compressed(D/'physical_fields.npz',theta=theta,r=r,A=A,field=field,psi=psi,v=v,
 density_before=Al[:,None]*np.cos(psi),density_after=Bl[:,None]*np.cos(psi),
 phase_before=before,phase_after=after,radial_before=Al,radial_after=Bl,
 pipe_r=rp,entrance_E=-entrance[:,None]*np.sin(psi),hermite_theta=theta[::10],hermite_power=power)

t=np.linspace(0,6,2401);qtr=.25;eps=.05;radius=.5
amt=modal_history(qtr,t)
phir=jv(0,nu*radius)/norm
force=amt@(lam[:-1]*co*phir)
atr=amt@(co*phir)+(1-np.sum(co*phir))*np.exp(-.5*(qtr*t)**2)
p0=np.repeat(np.array([.2,.8,1.4])*np.pi,3)
u0=np.tile(qtr*np.array([-.5,0,.5]),3)
ballistic=p0[None,:]+t[:,None]*u0[None,:]
du=cumulative_trapezoid(eps*force[:,None]*np.sin(ballistic),t,axis=0,initial=0)
dp=cumulative_trapezoid(du,t,axis=0,initial=0)
trajectories=ballistic+dp;energy=u0[None,:]+du
np.savez_compressed(D/'characteristics.npz',theta=t,psi=trajectories,u=energy,psi0=p0,u0=u0,
 q=qtr,epsilon=eps,radius=radius,force=force,local_density=atr)
np.savetxt(D/'csv/characteristics.csv',np.c_[np.repeat(t,len(p0)),np.tile(np.arange(len(p0)),len(t)),trajectories.ravel(),energy.ravel()],delimiter=',',header='theta,particle_label,psi,u',comments='')
check=dict(radial_weight_identity=float(max(abs(co*co-w[:-1]))),radial_history_vs_matrix=float(max(abs(Al-A[-1]))),
 reconstruction100_vs160_q0p8_theta6=float(max(abs(hv-energy_distribution(h,160)))),
 characteristic_scope='First-order trajectories in the calculated linear field, frozen radius r/a=.5; no nonlinear self-consistent feedback',
 characteristic_q=qtr,characteristic_epsilon=eps,phase_case=dict(q=.8,theta=6.,d=-6.55),
 integrated_before=float(w@hl[:,0].real),integrated_after=float(hermite_readout(h,.8,[-6.55])[0]))
(R/'checks/physical_figures_checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
print(json.dumps(check,indent=2))
