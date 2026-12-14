from pathlib import Path
import json,hashlib,platform,time
import numpy as np
from scipy.special import gammainc
from kinetic_model import *
R=Path(__file__).resolve().parents[1];O=R/'data';V=R/'checks'
start=time.time();lam,w,meta=spectrum(modes=128)
t=np.linspace(0,6,2401);ds=np.linspace(-10,5,1201)
out={'geometry':meta,'methods':{},'cases':[]}

hist={};states={}
for q in [.1,.25,.5,.8]:
    a,c,cp,f=volterra(lam,w,q,t)
    hist[f'C_{q}']=c;hist[f'Cp_{q}']=cp
    hist[f'force_{q}']=f
    h,m,hlocal=hermite_state(lam,w,q,6.,order=256)
    b=hermite_readout(h,q,ds);bm=hermite_readout(h,q,ds,2)
    ba=hermite_readout(hermite_state(np.array([1.]),np.array([1.]),q,6.,256)[0],q,ds)
    coldc=np.cos(np.sqrt(lam)*6)@w
    coldcp=-(np.sqrt(lam)*np.sin(np.sqrt(lam)*6))@w
    bcold=np.exp(-.5*(q*ds)**2)*(coldc+ds*coldcp)
    bound=np.sqrt(m['tailnorm']*gammainc(2,(q*ds)**2))
    states[f'B_{q}']=b;states[f'Bmom_{q}']=bm;states[f'Bavg_{q}']=ba
    states[f'Bcold_{q}']=bcold;states[f'bound_{q}']=bound
    j=np.argmax(abs(b));err=max(abs(b-bm))
    out['cases'].append(dict(q=q,theta=6.,C=h[0].real,Cp=(-1j*q*h[1]).real,
         d_opt=float(ds[j]),B_opt=float(b[j]),B_moment_at_opt=float(bm[j]),
         max_moment_error=float(err),max_radial_error=float(max(abs(b-ba))),
         tailnorm=m['tailnorm'],energy_error=abs(m['energy']-m['initial_energy'])))

q=.5;th=3.;h,m,hl=hermite_state(lam,w,q,th,256)
detail={'d':ds,'B':hermite_readout(h,q,ds),'Bmom':hermite_readout(h,q,ds,2),
        'hreal':h.real,'himag':h.imag,'tailnorm':np.array(m['tailnorm'])}
for n in [4,8,16,32,64]:detail[f'B_{n}']=hermite_readout(h,q,ds,n)
detail['bound2']=np.sqrt(m['tailnorm']*gammainc(2,(q*ds)**2))
detail['Bavg']=hermite_readout(hermite_state(np.array([1.]),np.array([1.]),q,th,256)[0],q,ds)
np.savez_compressed(O/'detail.npz',**detail)

qs=np.linspace(.1,1,37);dmap=np.linspace(-8,4,241)
bm=np.empty((len(qs),len(dmap)));be=bm.copy();ea=bm.copy();bb=bm.copy()
for j,q in enumerate(qs):
    h,m,_=hermite_state(lam,w,q,3.,192)
    b=hermite_readout(h,q,dmap);b2=hermite_readout(h,q,dmap,2)
    bavg=hermite_readout(hermite_state(np.array([1.]),np.array([1.]),q,3.,192)[0],q,dmap)
    bm[j]=b;be[j]=abs(b-b2);ea[j]=abs(b-bavg)
    bb[j]=np.sqrt(m['tailnorm']*gammainc(2,(q*dmap)**2))
np.savez_compressed(O/'scan.npz',q=qs,d=dmap,B=bm,moment_error=be,radial_error=ea,bound=bb)

from scipy.special import eval_hermitenorm,gammaln
v=np.linspace(-4.5,4.5,451);theta=np.linspace(0,6,121)
field=np.zeros((len(theta),len(v)),complex)
spec=np.zeros((len(theta),64))
for j,th in enumerate(theta):
    hh,_,_=hermite_state(lam,w,.5,float(th),160)
    for n in range(100):
        field[j]+=hh[n]*eval_hermitenorm(n,v)*np.exp(-.5*gammaln(n+1))
    field[j]*=np.exp(-v*v/2)/np.sqrt(2*np.pi)
    spec[j]=abs(hh[:64])**2
np.savez_compressed(O/'phase_space.npz',theta=theta,v=v,hreal=field.real,himag=field.imag,hermite_power=spec)

testd=np.linspace(-8,4,121);q=.5;th=3.
href,_,_=hermite_state(lam,w,q,th,256);bref=hermite_readout(href,q,testd)
checks=[]
for n in [600,1200,2400]:
    tt=np.linspace(0,th,n+1);_,cc,_,force=volterra(lam,w,q,tt)
    checks.append(dict(method='Volterra',resolution=n,error=float(max(abs(readout(tt,force,q,testd)-bref)))))
for n in [32,64,96,160,256]:
    hh,_,_=hermite_state(lam,w,q,th,n)
    checks.append(dict(method='Hermite',resolution=n,error=float(max(abs(hermite_readout(hh,q,testd)-bref)))))
for n in [120,240,480,960]:
    lf,wf,muf=finite_volume_spectrum(cells=n)
    hh,_,_=hermite_state(lf,wf,q,th,160)
    checks.append(dict(method='Radial finite volume',resolution=n,error=float(max(abs(hermite_readout(hh,q,testd)-bref))),mean_force=muf))
for n in [24,48,96]:
    bd,_=direct_velocity(lam,w,q,th,testd,nv=n,steps=1200)
    checks.append(dict(method='Discrete velocity',resolution=n,error=float(max(abs(bd-bref)))))
for n in [16,32,64]:
    ln,wn,_=spectrum(modes=n);hh,_,_=hermite_state(ln,wn,q,th,192)
    checks.append(dict(method='Radial Bessel modes',resolution=n,error=float(max(abs(hermite_readout(hh,q,testd)-bref)))))
out['methods']['convergence']=checks

hfree,_,_=hermite_state(np.array([0.]),np.array([1.]),.5,3.,192)
out['methods']['free_streaming_error']=float(max(abs(hermite_readout(hfree,.5,testd)-np.exp(-.5*(.5*(3+testd))**2))))
out['methods']['bound_violation']=float(np.max(be-bb))
out['methods']['moment_scan_max']=float(be.max())
out['methods']['radial_scan_max']=float(ea.max())
out['elapsed_seconds']=time.time()-start
out['versions']=dict(python=platform.python_version(),numpy=np.__version__)
np.savez_compressed(O/'histories.npz',theta=t,**hist)
np.savez_compressed(O/'readout.npz',d=ds,**states)
np.savetxt(O/'csv'/'history_q0.5.csv',np.c_[t,hist['C_0.5'],hist['Cp_0.5']],delimiter=',',header='theta,C,Cprime',comments='')
np.savetxt(O/'csv'/'readout_q0.5_theta3.csv',np.c_[ds,detail['B'],detail['Bmom'],detail['Bavg'],detail['bound2']],delimiter=',',header='d,B_exact,B_two_moments,B_radial_average,error_bound',comments='')
(O/'study_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
(V/'numerical_checks.json').write_text(json.dumps(out['methods'],indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
