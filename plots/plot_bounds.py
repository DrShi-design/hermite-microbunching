from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator,FormatStrFormatter
from matplotlib import patheffects as pe

root=Path(__file__).resolve().parents[1]
out=root/'figures'
out.mkdir(exist_ok=True)
def read(fname):
    return np.genfromtxt(root/'results'/fname,delimiter=',',names=True)
font='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else 'STIXGeneral'
plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':9.0,
    'axes.labelsize':10,'axes.linewidth':.85,'xtick.direction':'in','ytick.direction':'in',
    'pdf.fonttype':42,'svg.fonttype':'none','legend.fontsize':8,'legend.frameon':False})
def canvas(width):
    fig=plt.figure(figsize=(9/2.54,6.25/2.54))
    ax=fig.add_axes([.155,.205,width,.735])
    ax.tick_params(top=True,right=True)
    return fig,ax
def save(fig,name):
    fig.canvas.draw()
    for ax in fig.axes:
        b=ax.get_tightbbox(fig.canvas.get_renderer())
        assert b.x0>=-1 and b.y0>=-1 and b.y1<=fig.bbox.height+1 and b.x1<=fig.bbox.width+1
    for ext in ('pdf','png','svg'):
        fig.savefig(out/(name+'.'+ext),dpi=900 if ext=='png' else 400)
    fig.savefig(out/(name+'_preview.png'),dpi=180)
    plt.close(fig)
e=read('prefix_example.csv')
e=e[(e['prefix']>=49)&(e['prefix']<=57)]
m=e['prefix']
fig,ax=canvas(.80)
ax.set_yscale('log')
u=e['upper']*1e4
l=e['lower']*1e4
ax.fill_between(m,l,u,color='#d9e8ed')
ax.axhline(1,ls=(0,(3,2)),lw=1,color='#424951')
ax.plot(m,u,'o-',ms=4.3,lw=1.3,color='#195283',mfc='white',label=r'Upper $U_m$')
ax.plot(m,l,'v-',ms=4.3,lw=1.2,color='#b33b21',label=r'Lower $L_m^{\rm out}$')
ax.plot(m,e['sample_error']*1e4,'k.',ms=3.3,label='Sampled error')
ax.set(xlim=(48.5,57.5),ylim=(.014,27),xticks=np.arange(49,58,1),
       xlabel=r'Retained coefficients $m$',ylabel=r'Error divided by $\varepsilon_B$')
ax.set_yticks([.1,1,10],labels=['0.1','1','10'])
ax.legend(loc='lower left',borderaxespad=.25,handlelength=1.65,handletextpad=.45)
ax.annotate('53 fails',xy=(53,l[4]),xytext=(51.6,.32),fontsize=8.5,ha='center',color='#962e1b',
            arrowprops=dict(arrowstyle='-',lw=.8,color='#962e1b'))
ax.annotate('54 suffices',xy=(54,u[5]),xytext=(55.45,4.1),fontsize=8.5,ha='center',color='#174b80',
            arrowprops=dict(arrowstyle='-',lw=.8,color='#174b80'))
save(fig,'f10a_bounds')
s=read('prefix_scan.csv')
q=np.unique(s['q'])
t=np.unique(s['theta'])
fig,ax=canvas(.646)
z=s['refined_M'].reshape(len(q),len(t))
im=ax.pcolormesh(t,q,z,shading='nearest',cmap='viridis',vmin=0,vmax=75)
where=s['refined_gap']>0
ax.scatter(s['theta'][where],s['q'][where],marker='x',c='white',linewidths=.9,s=12,
           path_effects=[pe.withStroke(linewidth=1.8,foreground='#27283a')])
ax.set(xlabel=r'Interaction length $\theta$',ylabel=r'Energy spread $q$',
       xticks=[1,2,3,4,5,6],yticks=[.2,.4,.6,.8,1.])
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
cb=fig.colorbar(im,cax=fig.add_axes([.825,.205,.032,.735]),ticks=np.arange(0,76,15))
cb.set_label(r'Sufficient count $M_+$',fontsize=9,labelpad=3)
save(fig,'f10b_prefix')

