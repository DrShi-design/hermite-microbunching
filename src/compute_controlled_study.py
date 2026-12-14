from pathlib import Path
import sys,json,time,platform
import numpy as np
from scipy.special import eval_hermitenorm,gammaln
from kinetic_model import *
from controlled_hermite import *
R=Path(__file__).resolve().parents[1];D=R/'data';V=R/'checks'
start=time.perf_counter();lam,w,meta=spectrum(modes=128)
d=np.linspace(-8,4,241);out=dict(scope='Closed Hermite-Galerkin evolution and finite output reconstruction for the specified radial spectrum',geometry=meta,cases=[],timing=[],checks={})

representatives=[(.25,3.),(.5,3.),(.8,6.),(1.,6.)]
for tol in [1e-4,1e-6]:
 for q,th in representatives:
  a=select_orders(lam,w,q,th,d,tol)
  ref=hermite_readout(hermite_state(lam,w,q,th,256)[0],q,d)
  full,_,_,_=finite_response(lam,w,q,d,a['state'],a['residuals'])
  err=float(max(abs(a['response']-ref)));bd=float(max(a['bound']))
  assert err<=tol and np.all(abs(a['response']-ref)<=a['bound']+3e-13)
  row=dict(q=q,theta=th,tolerance=tol,N=a['N'],M=a['M'],error=err,bound=bd,evolution_error=float(max(abs(full-ref))),evolution_bound=float(max(a['evolution_bound'])),reconstruction_bound=float(max(a['reconstruction_bound'])),attempts=a['attempts'])
  out['cases'].append(row);print('case',row,flush=True)

q=.8;th=6.;orders=[4,6,8,12,16,24,32,40,48,56,64,72,80]
href,_,hlref=hermite_state(lam,w,q,th,256);ref=hermite_readout(href,q,d)
accuracy=[]
for n in orders:
 st,rr,_=finite_state(lam,w,q,th,n)
 val,bound,_,_=finite_response(lam,w,q,d,st,rr)
 s=np.sqrt(1+lam/q**2);difference=-hlref.copy();difference[:,:n]+=st;difference[:,0]*=s
 state_error=np.sqrt(np.sum(w[:,None]*abs(difference)**2))
 accuracy.append([n,max(abs(val-ref)),max(bound),state_error,np.sum(w*rr)])
np.savetxt(D/'csv/closed_model_accuracy.csv',accuracy,delimiter=',',header='N,response_error,response_bound,state_error,state_bound',comments='')

v=np.linspace(-4.5,4.5,451);psi=np.linspace(0,2*np.pi,321)
fields={};sel=select_orders(lam,w,q,th,np.array([-6.55]),1e-4)
for label,n in [('underresolved',16),('selected',sel['N'])]:
 st,rr,_=finite_state(lam,w,q,th,n);h=w@st
 phase=np.zeros(len(v),complex)
 for m in range(n):phase+=h[m]*eval_hermitenorm(m,v)*np.exp(-.5*gammaln(m+1))
 phase*=np.exp(-v*v/2)/np.sqrt(2*np.pi)
 fields[label]=np.real(phase[:,None]*np.exp(1j*psi[None,:]-1j*q*(-6.55)*v[:,None]))
 fields[label+'_B']=np.array(hermite_readout(h,q,[-6.55])[0])
np.savez_compressed(D/'finite_phase_space.npz',v=v,psi=psi,selected_N=sel['N'],**fields)

qs=np.linspace(.1,1.,19);ths=np.linspace(.5,6.,23)
ngrid=np.zeros((len(qs),len(ths)),int);mgrid=ngrid.copy();errgrid=ngrid.astype(float);boundgrid=errgrid.copy()
for i,q in enumerate(qs):
 for j,th in enumerate(ths):
  a=select_orders(lam,w,float(q),float(th),d,1e-4)
  ref=hermite_readout(hermite_state(lam,w,float(q),float(th),256)[0],float(q),d)
  e=abs(a['response']-ref)
  assert max(e)<=1e-4 and np.all(e<=a['bound']+3e-13),(q,th,max(e-a['bound']))
  ngrid[i,j]=a['N'];mgrid[i,j]=a['M'];errgrid[i,j]=max(e);boundgrid[i,j]=max(a['bound'])
 print('scan row',i+1,'of',len(qs),'elapsed_s',round(time.perf_counter()-start,2),flush=True)

dmap=np.linspace(-8,4,161);output_orders=np.zeros((len(qs),len(dmap)),int);map_error=np.zeros_like(output_orders,float)
for i,q in enumerate(qs):
 a=select_orders(lam,w,float(q),6.,dmap,1e-4)
 ref=hermite_readout(hermite_state(lam,w,float(q),6.,256)[0],float(q),dmap)
 for m in range(1,a['N']+1):
  val,bd,_,_=finite_response(lam,w,float(q),dmap,a['state'],a['residuals'],m)
  take=(output_orders[i]==0)&(bd<=1e-4)
  output_orders[i,take]=m;map_error[i,take]=abs(val[take]-ref[take])
 assert np.all(output_orders[i]>0) and max(map_error[i])<=1e-4
np.savez_compressed(D/'controlled_scan.npz',q=qs,theta=ths,N=ngrid,M=mgrid,error=errgrid,bound=boundgrid,d=dmap,output_order=output_orders,output_error=map_error)
out['checks']['scan']=dict(interaction_cases=int(ngrid.size),dispersion_samples_per_case=len(d),maximum_error=float(errgrid.max()),maximum_bound=float(boundgrid.max()),N_range=[int(ngrid.min()),int(ngrid.max())],M_range=[int(mgrid.min()),int(mgrid.max())],maximum_observation_map_error=float(map_error.max()))

geometry=[]
for chi in [.2,.5,1.,2.,5.]:
 for wall in [1.05,1.2,2.,5.]:
  l,ww,_=spectrum(chi,wall,128)
  a=select_orders(l,ww,.5,3.,d,1e-4)
  ref=hermite_readout(hermite_state(l,ww,.5,3.,256)[0],.5,d)
  e=float(max(abs(a['response']-ref)));assert e<=1e-4
  geometry.append(dict(chi=chi,wall=wall,N=a['N'],M=a['M'],error=e,bound=float(max(a['bound']))))
out['checks']['geometry']=geometry

quadrature=[]
for intervals in [64,96,128,256,512]:
 st,rr,info=finite_state(lam,w,.8,6.,64,intervals)
 quadrature.append(dict(intervals=intervals,bound=float(max(observable_bound(lam,w,.8,d,rr))),raw_residual_integral=float(w@np.array([x['raw_integral'] for x in info]))))
out['checks']['residual_quadrature']=quadrature

direct,unused=direct_velocity(lam,w,.8,6.,d,nv=96,steps=2400)
ref=hermite_readout(hermite_state(lam,w,.8,6.,256)[0],.8,d)
out['checks']['direct_velocity_q08_theta6']=float(max(abs(direct-ref)))
for n in [64,128,256]:
 l,ww,_=spectrum(modes=n)
 val=hermite_readout(hermite_state(l,ww,.8,6.,256)[0],.8,d)
 out['checks'][f'radial_modes_{n}_q08_theta6']=float(max(abs(val-ref)))

for q,th in representatives:
 ref=hermite_readout(hermite_state(lam,w,q,th,256)[0],q,d)
 for nt in [150,300,600,1200,2400]:
  tt=np.linspace(0,th,nt+1);_,_,_,force=volterra(lam,w,q,tt);vb=readout(tt,force,q,d)
  if max(abs(vb-ref))<=1e-6:break
 methods={
  'Residual-selected':lambda:select_orders(lam,w,q,th,d,1e-6),
  'Fixed96':lambda:hermite_readout(hermite_state(lam,w,q,th,96)[0],q,d),
  'Volterra':lambda:readout(tt,volterra(lam,w,q,tt)[3],q,d)}
 for name,call in methods.items():
  call();times=[]
  for rep in range(7):
   ts=time.perf_counter();result=call();times.append(time.perf_counter()-ts)
  val=result['response'] if name=='Residual-selected' else result
  row=dict(q=q,theta=th,method=name,median_seconds=float(np.median(times)),minimum_seconds=float(min(times)),maximum_seconds=float(max(times)),raw_seconds=times,error=float(max(abs(val-ref))),resolution=(dict(N=result['N'],M=result['M']) if name=='Residual-selected' else (96 if name=='Fixed96' else nt)))
  out['timing'].append(row);print('timing',row,flush=True)

out['elapsed_seconds']=time.perf_counter()-start
out['versions']=dict(python=platform.python_version(),numpy=np.__version__,processor=platform.processor(),blas_threads=1)
out['limitations']=['Analytic truncation bounds do not include radial discretization, physical-model discrepancy, or floating-point rounding.','The displayed tolerances are sufficient conditions, not minimal required orders.','No universal runtime advantage is claimed; residual control has a measured overhead.','No new particle simulation, measured beamline data, or full magnetic lattice is represented.']
(D/'controlled_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
(V/'controlled_checks.json').write_text(json.dumps(out['checks'],indent=2),encoding='utf-8')
from export_controlled_tables import export_tables
export_tables(R,out)
print('COMPLETED',out['elapsed_seconds'],out['checks']['scan'],flush=True)
