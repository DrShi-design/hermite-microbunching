from pathlib import Path
import sys,time,json,platform
import numpy as np
from scipy.linalg import cholesky_banded,cho_solve_banded,eigh_tridiagonal
from scipy.special import roots_hermitenorm,jv
from kinetic_model import spectrum,hermite_state,hermite_readout
from controlled_hermite import select_orders
R=Path(__file__).resolve().parents[1];D=R/'data';V=R/'checks';V.mkdir(exist_ok=True)
start=time.perf_counter();lam,w,meta=spectrum(modes=128);q=.8;th=6.;d=np.linspace(-8,4,241)
ref=hermite_readout(hermite_state(lam,w,q,th,256)[0],q,d)

def coupled(cells,nv,steps):
 wall=1.2;chi=1.;dr=wall/cells;edge=np.arange(cells+1)*dr
 mass=np.diff(edge**2);nb=int(round(1/dr));assert abs(nb*dr-1)<1e-12
 faces=2*edge[1:-1]/dr;diag=chi**2*mass
 diag[:-1]+=faces;diag[1:]+=faces;diag[-1]+=4*wall/dr
 ab=np.zeros((2,cells));ab[1]=diag/mass;ab[0,1:]=-faces/np.sqrt(mass[:-1]*mass[1:])
 factor=cholesky_banded(ab,lower=False);rootmass=np.sqrt(mass[:nb]);weightsr=mass[:nb]
 v,weightsv=roots_hermitenorm(nv);weightsv/=np.sqrt(2*np.pi);u=q*v
 def field(a):
  b=np.zeros(cells,complex);b[:nb]=rootmass*a
  return chi**2*cho_solve_banded((factor,False),b,check_finite=False)[:nb]/rootmass/meta['mu']
 def rhs(g):
  force=field(g@weightsv)
  return -1j*u[None,:]*g-1j*force[:,None]*v[None,:]/q
 def energy(g):
  a=g@weightsv
  return float(np.dot(weightsr,np.abs(g)**2@weightsv)+np.dot(weightsr,a.conj()*field(a)).real/q**2)
 g=np.ones((nb,nv),complex);e0=energy(g);dt=th/steps;t0=time.perf_counter()
 for _ in range(steps):
  k1=rhs(g);k2=rhs(g+.5*dt*k1);k3=rhs(g+.5*dt*k2);k4=rhs(g+dt*k3)
  g+=dt*(k1+2*k2+2*k3+k4)/6
 elapsed=time.perf_counter()-t0;mean=weightsr@g
 out=(np.exp(-1j*d[:,None]*u[None,:])@(weightsv*mean)).real
 return out,dict(cells=cells,beam_cells=nb,velocity_nodes=nv,time_steps=steps,max_response_difference=float(max(abs(out-ref))),exit_density=float((mean@weightsv).real),quadratic_invariant_relative_drift=abs(energy(g)-e0)/e0,wall_seconds=elapsed),g,v,(edge[:nb]+edge[1:nb+1])/2

rows=[];arrays={}
for nc,nv,nt in [(60,96,2400),(120,96,2400),(240,96,2400),(480,96,2400),(240,48,2400),(240,96,1200)]:
 out,row,g,v,r=coupled(nc,nv,nt);rows.append(row);arrays[f'B_{nc}_{nv}_{nt}']=out
 print('coupled',row,flush=True)
 if (nc,nv,nt)==(480,96,2400):arrays.update(coupled_g=g,coupled_v=v,coupled_r=r)
np.savez_compressed(D/'revision_coupled_solver.npz',d=d,reference=ref,**arrays)

theta=np.linspace(0,6,241)
def projected_history(order):
 hh=np.zeros((len(theta),order),complex)
 for l,ww in zip(lam,w):
  off=q*np.sqrt(np.arange(1,order,dtype=float));off[0]=np.sqrt(q*q+l)
  ev,vec=eigh_tridiagonal(np.zeros(order),off);scale=np.sqrt(1+l/q**2)
  h=scale*(vec@(np.exp(-1j*ev[:,None]*theta[None,:])*vec[0,:,None]));h[0]/=scale
  hh+=ww*h.T
 return hh
hh=projected_history(256);h16=projected_history(16)
basis=np.empty((256,len(d)),complex);basis[0]=np.exp(-.5*(q*d)**2)
for m in range(1,256):basis[m]=basis[m-1]*(-1j*q*d)/np.sqrt(m)
B=(hh@basis).real;B16=(h16@basis[:16]).real
assert np.max(abs(B[-1]-ref))<2e-12
_,_,hl=hermite_state(lam,w,q,6.,256)
nu=np.sqrt(1/(lam[:-1]*meta['mu'])-1);norm=np.sqrt(jv(0,nu)**2+jv(1,nu)**2);co=2*jv(1,nu)/(nu*norm)
rr=np.linspace(0,1,241);radbasis=co[:,None]*jv(0,nu[:,None]*rr[None,:])/norm[:,None]
remainder=1-radbasis.sum(axis=0);ds=-6.55
local=np.array([hermite_readout(x,q,[ds])[0] for x in hl[:-1]])@radbasis+remainder*np.exp(-.5*(q*(6+ds))**2)
local2=np.array([hermite_readout(x,q,[ds],2)[0] for x in hl[:-1]])@radbasis+remainder*np.exp(-.5*(q*ds)**2)*np.exp(-.5*(q*6)**2)*(1-ds*q*q*6)
havg=hermite_state(np.array([1.]),np.array([1.]),q,6.,256)[0];bavg=hermite_readout(havg,q,[ds])[0]
np.savez_compressed(D/'revision_physical_maps.npz',theta=theta,d=d,B=B,B16=B16,hbar=hh,r=rr,local_B=local,local_B2=local2,B_average=bavg,q=q,selected_d=ds)

selection=[]
for tol in [1e-3,1e-4,1e-5,1e-6]:
 a=select_orders(lam,w,q,6.,d,tol);row=dict(tolerance=tol,N=a['N'],M=a['M'],max_error=float(max(abs(a['response']-ref))),max_bound=float(max(a['bound'])),output_fraction=a['M']/a['N'])
 assert row['max_error']<=row['max_bound']<=tol
 selection.append(row);print('selection',row,flush=True)
report={'initial_study_date':'2026-12-04','coupled_solver':rows,'selection':selection,'new_calculations_only':True,'no_PIC_or_experiments':True,'q':q,'theta':6.,'chi':1.,'wall':1.2,'d_samples':241,'d_limits':[-8,4],'numpy':np.__version__,'python':platform.python_version(),'elapsed_seconds':time.perf_counter()-start}
(D/'revision_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(V/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',report['elapsed_seconds'],flush=True)
