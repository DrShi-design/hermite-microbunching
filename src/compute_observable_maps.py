from pathlib import Path
import numpy as np,json
from kinetic_model import spectrum,hermite_state,hermite_readout
R=Path(__file__).resolve().parents[1];D=R/'data'
lam,w,meta=spectrum(modes=128);q=.8;theta=6.
d=np.linspace(-8,4,241);psi=np.linspace(0,2*np.pi,361)
h,_,_=hermite_state(lam,w,q,theta,256)
ref=hermite_readout(h,q,d)
h16,_,_=hermite_state(lam,w,q,theta,16)
finite=hermite_readout(h16,q,d)
two=hermite_readout(h,q,d,2)
maps=dict(d=d,psi=psi,B=ref,B16=finite,B2=two,
 downstream_density=ref[:,None]*np.cos(psi),
 finite_density_error=(finite-ref)[:,None]*np.cos(psi))
np.savez_compressed(D/'observable_maps.npz',**maps)
I=10.;gamma=20.;a=.0005;beta=np.sqrt(1-gamma**-2)
eps0=8.8541878128e-12;me=9.1093837139e-31;c=299792458.;e=1.602176634e-19
IA=4*np.pi*eps0*me*c**3/e
ksc=np.sqrt(4*I*meta['mu']/(IA*beta**3*gamma**3*a*a))
k=gamma/a;eta=k/(beta*beta*gamma**3)
results=dict(physical_model='Linear, frozen transverse coordinates, ideal external shear',
 q=q,theta=theta,reference_order=256,finite_order=16,radial_roots=128,
 max_signed_error_amplitude=float(np.max(abs(finite-ref))),
 density_map_max=float(np.max(abs(ref))),
 linearized_entrance_amplitude=.01,
 illustrative_ksc_per_m=float(ksc),illustrative_interaction_length_m=float(theta/ksc),
 illustrative_rms_energy_spread_keV=float(q*ksc/eta*510.99895),
 illustrative_R56_m=float(-6.55/(gamma*gamma*ksc)))
(R/'checks/observable_map_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
