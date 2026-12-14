from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
import paper_plot_style as style
style.apply();cm=1/2.54
W=Path(__file__).resolve().parents[1]
O=Path(sys.argv[1]) if len(sys.argv)>1 else W/'figures';O.mkdir(parents=True,exist_ok=True)
fig=plt.figure(figsize=(17*cm,4.3*cm));ax=fig.add_axes([.015,.04,.97,.92]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for xx,ww,fc in [(.02,.20,'#edf2f7'),(.27,.25,'#d5e7f4'),(.58,.16,'#f8dfc0')]:
 ax.add_patch(Rectangle((xx,.33),ww,.43,facecolor=fc,edgecolor='#304353',lw=1.1))
ax.text(.12,.59,r'$F_q(u)[1+\epsilon\cos\psi]$',ha='center',va='center',fontsize=9)
ax.text(.12,.19,r'$\theta=0$',ha='center',fontsize=9)
ax.text(.395,.61,'Space-charge interaction',ha='center',fontsize=8.6)
ax.text(.395,.43,r'$0<s<L,\quad r<r_w$',ha='center',fontsize=9)
ax.text(.395,.15,r'$h(r,u,\theta),\quad C=\langle\int h\,du\rangle_n$',ha='center',fontsize=9)
ax.text(.66,.60,r'$\psi\mapsto\psi+du$',ha='center',fontsize=9)
ax.text(.66,.42,r'$d\propto R_{56}$',ha='center',fontsize=9)
for x1,x2 in [(.22,.27),(.52,.58),(.74,.80)]:
 ax.add_patch(FancyArrowPatch((x1,.55),(x2,.55),arrowstyle='-|>',mutation_scale=12,lw=1.2,color='#304353'))
ax.plot([.80,.80],[.34,.75],color='#a82132',lw=2)
ax.text(.80,.14,r'$B=\langle\int h e^{-idu}\,du\rangle_n$',ha='center',fontsize=9)
handles=[Rectangle((0,0),1,1,fc='#d5e7f4',ec='#304353'),Rectangle((0,0),1,1,fc='#f8dfc0',ec='#304353'),Line2D([0],[0],color='#a82132',lw=2)]
ax.legend(handles,['Interaction','Dispersion','Observation'],loc='center left',bbox_to_anchor=(.81,.59),frameon=False,fontsize=8,handlelength=1.2,labelspacing=.7)

for ext in ['pdf','svg','png']:fig.savefig(O/('transport_schematic.'+ext),dpi=1200 if ext=='png' else 400,facecolor='white')
plt.close(fig)
print('Saved model transport diagram')
