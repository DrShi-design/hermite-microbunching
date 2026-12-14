from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,LogNorm,BoundaryNorm
from matplotlib.patches import Circle,Wedge,FancyArrowPatch
from matplotlib import patheffects as pe
from matplotlib.ticker import FuncFormatter
from scipy.special import gammaln
R=Path(__file__).resolve().parents[1];W=R;D=R/'data';O=W/'figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Times New Roman','STIXGeneral'] if 'Times New Roman' in {f.name for f in matplotlib.font_manager.fontManager.ttflist} else ['STIXGeneral'],'font.size':9,'axes.labelsize':10,'axes.linewidth':.85,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.35,'legend.fontsize':7.5,'legend.frameon':False,'xtick.direction':'in','ytick.direction':'in'})
cm=1/2.54;div=LinearSegmentedColormap.from_list('signed_field',['#16488c','#518dc5','#c5dfec','#fafafa','#f3c6b3','#d65a4c','#a7102b'])
F=np.load(D/'physical_fields.npz');T=np.load(D/'characteristics.npz');V=np.load(D/'revision_physical_maps.npz');C=np.load(D/'controlled_scan.npz')
receipts=[]
def canvas(color=False,square=False):
 fig=plt.figure(figsize=(9.0*cm,6.25*cm))
 ax=fig.add_axes([.155,.205,.64 if color else .80,.735]);cax=fig.add_axes([.825,.205,.032,.735]) if color else None
 return fig,ax,cax
def save(fig,ax,name,source,claim):
 for a in fig.axes:
  a.set_title('');a.grid(False);a.tick_params(top=True,right=True,direction='in',length=3,width=.8,labelsize=8.5)
  a.minorticks_off()
 fig.canvas.draw();renderer=fig.canvas.get_renderer();clipped=[]
 for a in fig.axes:
  texts=[a.xaxis.label,a.yaxis.label]+a.get_xticklabels()+a.get_yticklabels()
  if a.get_legend():texts+=a.get_legend().get_texts()
  for t in texts:
   if not t.get_visible() or not t.get_text():continue
   b=t.get_window_extent(renderer)
   if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.width+.5 or b.y1>fig.bbox.height+.5:clipped.append(t.get_text())
 assert not clipped,(name,clipped)
 for ext in ['pdf','svg','png']:fig.savefig(O/(name+'.'+ext),dpi=1200 if ext=='png' else 400,facecolor='white')
 fig.savefig(O/(name+'_preview.png'),dpi=180,facecolor='white')
 receipts.append({'name':name,'data_source':source,'theory_or_comparison':claim,'smoothing':False,'embedded_panel_letters':False,'embedded_title':False,'clipped_text':clipped,'pdf_sha256':hashlib.sha256((O/(name+'.pdf')).read_bytes()).hexdigest()});plt.close(fig)
def heat(x,y,z,label,limit,log=False):
 fig,ax,cax=canvas(True)
 norm=LogNorm(*limit,clip=True) if log else None
 im=ax.pcolormesh(x,y,z,shading='nearest',cmap='viridis' if log else div,norm=norm,vmin=None if log else -limit,vmax=None if log else limit,rasterized=True)
 ticks=[10.**k for k in range(int(np.ceil(np.log10(limit[0]))),int(np.log10(limit[1]))+1,2)] if log else [-limit,0,limit]
 if log and ticks[-1]<limit[1]:ticks.append(limit[1])
 fmt=FuncFormatter(lambda value,pos: ('$10^{'+str(int(round(np.log10(value))))+'}$') if np.isclose(np.log10(value),round(np.log10(value))) else '$'+f'{value:g}'+'$') if log else None
 cb=fig.colorbar(im,cax=cax,ticks=ticks,format=fmt);cb.set_label(label,labelpad=3,fontsize=9)
 return fig,ax

fig,ax,_=canvas(False,True);ax.set_aspect('equal')
ax.add_patch(Circle((0,0),1.2,fc='#f0f1f2',ec='none'));ax.add_patch(Circle((0,0),1,fc='#dbeaf5',ec='none'))
for r in np.arange(.1,1.2,.1):ax.add_patch(Circle((0,0),r,fc='none',ec='#98afc0',lw=.45))
ax.add_patch(Wedge((0,0),.70,0,360,width=.01,fc='#dc9b27',ec='none'))
ax.add_patch(Circle((0,0),1,fc='none',ec='#174c78',lw=1.1));ax.add_patch(Circle((0,0),1.2,fc='none',ec='#30363b',lw=1.5))
ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),xticks=[-1,-.5,0,.5,1],yticks=[-1,-.5,0,.5,1],xlabel=r'$x/a$',ylabel=r'$y/a$')
save(fig,ax,'f02a_geometry','120 annular cells at wall/a=1.2; every tenth face shown; highlighted cell [0.69,0.70]a','Geometry and independent radial Poisson discretization')
xx=np.r_[-F['pipe_r'][:0:-1],F['pipe_r']];E=np.r_[F['entrance_E'][:0:-1],F['entrance_E']]
fig,ax=heat(F['psi']/np.pi,xx,E,r'$E_z/E_*$',1.6)
ax.contour(F['psi']/np.pi,xx,E,levels=[-.8,0,.8],colors='#304353',linewidths=.45,alpha=.65)
for rr in [-1,1]:ax.axhline(rr,color='#30363b',ls='--',lw=.7)
ax.set(xlabel=r'$\psi/\pi$',ylabel=r'$x/a$',xticks=[0,.5,1,1.5,2],yticks=[-1.2,-.6,0,.6,1.2])
save(fig,ax,'f02b_field','physical_fields.npz: entrance_E, psi, pipe_r; exact reflection about x=0','Signed longitudinal field, beam edge and vacuum annulus')

take=abs(F['v'])<=3
for suffix,key in [('a','phase_before'),('b','phase_after')]:
 z=F[key][take];label=(r'$q\,\mathrm{Re}[\bar h e^{i\psi}]$' if suffix=='a' else r'$q\,\mathrm{Re}[\bar h e^{i(\psi-du)}]$');fig,ax=heat(F['psi']/np.pi,F['v'][take],z,label,.4)
 ax.contour(F['psi']/np.pi,F['v'][take],z,levels=[-.24,-.08,.08,.24],colors='#30363b',linewidths=.35,alpha=.55)
 ax.set(xlabel=r'$\psi/\pi$',ylabel=r'$u/q$',xticks=[0,.5,1,1.5,2],yticks=[-3,-1.5,0,1.5,3],ylim=(-3,3))
 save(fig,ax,'f03'+suffix+'_phase','physical_fields.npz: '+key+'; full Gaussian-weighted Fourier perturbation','Shear changes cancellation between energy slices without changing particle energy')

ps=np.linspace(0,2*np.pi,321);tt=T['theta'][::4]
for suffix,z,label in [('a',np.cos(ps[:,None])*T['local_density'][::4][None,:],r'$\delta n/(\epsilon n_0)$'),('b',-np.sin(ps[:,None])*T['force'][::4][None,:],r'$E_z/E_*$')]:
 limit=float(np.ceil(abs(z).max()*10)/10);fig,ax=heat(tt,ps/np.pi,z,label,limit)
 ax.contour(tt,ps/np.pi,z,levels=[-.5*limit,.5*limit],colors='#304353',linewidths=.4,alpha=.5)
 ax.set(xlabel=r'$\theta$',ylabel=r'$\psi/\pi$',xticks=[0,2,4,6],yticks=[0,.5,1,1.5,2])
 save(fig,ax,'f04'+suffix+'_evolution','characteristics.npz: local_density, force, theta; q=.25 r/a=.5','Quadrature between density and restoring field during plasma oscillations')

fig,ax=heat(tt,ps/np.pi,-np.sin(ps[:,None])*T['force'][::4][None,:],r'$E_z/E_*$',1.3)
colors=['#10263d','#a06b00','#216d39'];patterns=['--','-',':']
for j in range(6):
 c=j%3;line=ax.plot(T['theta'],T['psi'][:,j]/np.pi,color=colors[c],ls=patterns[c],lw=1.2,label=fr'$u_0/q={[-.5,0,.5][c]:g}$' if j<3 else None)[0]
 line.set_path_effects([pe.Stroke(linewidth=2.,foreground='white'),pe.Normal()])
ax.legend(loc='upper right',prop={'size':7},handlelength=1.6)
ax.set(xlabel=r'$\theta$',ylabel=r'$\psi/\pi$',xticks=[0,2,4,6],yticks=[0,.5,1,1.5,2],ylim=(0,2))
save(fig,ax,'f05a_characteristics','characteristics.npz: first six psi tracks, unmodified trajectories','First-order characteristic response in the computed linear field')
fig,ax,_=canvas();t=T['theta'];dx=(T['psi']-T['psi'][0]-t[:,None]*T['u'][0])/float(T['epsilon']);du=(T['u']-T['u'][0])/float(T['epsilon'])
ax.axhline(0,color='#b0b0b0',lw=.5);ax.axvline(0,color='#b0b0b0',lw=.5)
for j in range(3):
 ax.plot(dx[:,j],du[:,j],color=colors[j],ls=patterns[j],label=fr'$u_0/q={[-.5,0,.5][j]:g}$')
 for tm in [1.,3.2,5.]:
  k=int(np.searchsorted(t,tm));ax.add_patch(FancyArrowPatch((dx[k-15,j],du[k-15,j]),(dx[k+15,j],du[k+15,j]),arrowstyle='-|>',mutation_scale=7,color=colors[j],lw=.7))
 ax.plot(dx[-1,j],du[-1,j],'s',mfc='white',mec=colors[j],ms=3.7)
ax.plot(0,0,'o',mfc='black',mec='black',ms=3.5);ax.legend(loc='upper right',prop={'size':7.4})
ax.set(xlabel=r'$\Delta\psi/\epsilon$',ylabel=r'$\Delta u/\epsilon$',xlim=(-.1,1.95),ylim=(-1,1.5),xticks=[0,.5,1,1.5],yticks=[-1,-.5,0,.5,1,1.5])
save(fig,ax,'f05b_deflections','characteristics.npz: psi,u,epsilon; unperturbed orbit subtracted','Characteristic displacements isolate the field response from thermal streaming')

fig,ax=heat(V['theta'],V['d'],V['B'].T,r'$B(\theta,d)$',1.5)
ax.plot(V['theta'],-V['theta'],'--',color='#f2f2f2',lw=.9,path_effects=[pe.Stroke(linewidth=1.5,foreground='#34455b'),pe.Normal()])
ax.contour(V['theta'],V['d'],V['B'].T,levels=[-.5,.5,1.],colors='#20364d',linewidths=.35,alpha=.65)
ax.set(xlabel=r'$\theta$',ylabel=r'$d$',xticks=[0,2,4,6],yticks=[-8,-4,0,4])
save(fig,ax,'f06a_response','revision_physical_maps.npz: theta,d,B; independently computed 256-order history','Finite length and shear dependence of recovered density; free-streaming line d=-theta')
fig,ax=heat(V['theta'],np.arange(65),abs(V['hbar'][:,:65].T)**2,r'$|\bar h_m|^2$',(1e-7,2),True)
ax.set(xlabel=r'$\theta$',ylabel=r'$m$',xticks=[0,2,4,6],yticks=[0,16,32,48,64],ylim=(-.5,64.5))
save(fig,ax,'f06b_moments','revision_physical_maps.npz: hbar,theta; no smoothing','Phase mixing transfers distribution information from low to high Hermite moments')

psi=np.linspace(0,2*np.pi,321)
errs=[V['local_B']-V['local_B2'],V['local_B']-float(V['B_average'])]
for suffix,error in zip(['a','b'],errs):
 limit=float(np.ceil(np.max(abs(error))*100)/100)
 z=error[:,None]*np.cos(psi);fig,ax=heat(psi/np.pi,V['r'],z,r'$\Delta n/(\epsilon n_0)$',limit)
 ax.contour(psi/np.pi,V['r'],z,levels=[-.5*limit,.5*limit],colors='#30363b',linewidths=.4,alpha=.6)
 ax.set(xlabel=r'$\psi/\pi$',ylabel=r'$r/a$',xticks=[0,.5,1,1.5,2],yticks=[0,.25,.5,.75,1])
 save(fig,ax,'f07'+suffix+'_density_error','revision_physical_maps.npz: local_B,local_B2,B_average','Distinct downstream spatial errors of two-moment reconstruction and transverse averaging')

acc=np.genfromtxt(D/'csv/closed_model_accuracy.csv',delimiter=',',skip_header=1)
fig,ax,_=canvas();ax.semilogy(acc[:,0],acc[:,1],color='#16488c',label='Evolution error');ax.semilogy(acc[:,0],acc[:,2],'--',color='#b02a37',label='Residual bound')
ax.set(xlabel=r'Evolved coefficients $N$',ylabel='Absolute response error',xlim=(0,80),ylim=(1e-14,20),xticks=[0,20,40,60,80],yticks=[1e-12,1e-8,1e-4,1]);ax.legend(loc='lower left',prop={'size':7.5})
save(fig,ax,'f08a_evolution_error','csv/closed_model_accuracy.csv; unmodified measured errors and computed bounds','Evolution error decreases with resolved order and lies below residual estimate')
fig,ax=heat(V['theta'],V['d'],(V['B16']-V['B']).T,r'$B^{(16)}-B$',1.5)
ax.set(xlabel=r'$\theta$',ylabel=r'$d$',xticks=[0,2,4,6],yticks=[-8,-4,0,4])
save(fig,ax,'f08b_response_error','revision_physical_maps.npz: B16-B','Insufficient evolution order creates a false downstream response')

S=np.load(D/'continuous_scan.npz')
fig,ax,cax=canvas(True);z=S['N'];levels=np.unique(z)
assert np.array_equal(C['theta'],S['theta']) and np.array_equal(C['q'],S['q'])
categories=np.searchsorted(levels,z);edges=np.arange(len(levels)+1)-.5
im=ax.pcolormesh(S['theta'],S['q'],categories,shading='nearest',cmap=plt.get_cmap('viridis',len(levels)),norm=BoundaryNorm(edges,len(levels)),rasterized=True)
cb=fig.colorbar(im,cax=cax,ticks=np.arange(len(levels)));cb.set_ticklabels([str(int(n)) for n in levels]);cb.set_label(r'Evolved coefficients $N$',fontsize=9,labelpad=3)
ax.set(xlabel=r'$\theta$',ylabel=r'$q$',xticks=[1,2,3,4,5,6],yticks=[.1,.4,.7,1])
save(fig,ax,'f09a_evolution_orders','continuous_scan.npz: N,q,theta; 437 continuous-interval selections','Evolved order depends on accumulated phase mixing; actual categorical order levels')
ds=C['d'];m=np.arange(81);y=(.8*ds)**2
kernel=np.exp(-y[None,:]+m[:,None]*np.log(np.maximum(y,1e-300))[None,:]-gammaln(m[:,None]+1));kernel[:,y==0]=0;kernel[0,y==0]=1
fig,ax=heat(ds,m,kernel,r'$e^{-q^2d^2}(q^2d^2)^m/m!$',(1e-5,1),True)
ii=np.argmin(abs(C['q']-.8));assert abs(C['q'][ii]-.8)<1e-12
ax.step(ds,C['output_order'][ii]-.5,where='mid',color='white',lw=1.1,label=r'$m=M-1/2$',path_effects=[pe.Stroke(linewidth=1.8,foreground='black'),pe.Normal()])
ax.plot(ds,y,'--',color='#e9ca62',lw=1,label=r'$m=q^2d^2$');ax.legend(loc='upper right',labelcolor='white',prop={'size':7.1},handlelength=1.5)
ax.set(xlabel=r'$d$',ylabel=r'$m$',xticks=[-8,-4,0,4],yticks=[0,20,40,60,80],ylim=(-.5,80.5))
save(fig,ax,'f09b_observation_weights','Exact squared Fourier-Hermite weights; controlled_scan.npz output_order row q=.8','Observation weighting shifts to higher moments with shear; retained-order boundary is selected from finite solution')
(O/'FIGURE_MANIFEST.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved',len(receipts),'original numerical panels.',flush=True)
