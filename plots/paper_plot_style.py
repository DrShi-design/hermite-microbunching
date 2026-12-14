from pathlib import Path
import hashlib,json
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import NullLocator
from cycler import cycler
BLUE=(.055,.255,.510);RED=(.690,.080,.090);GREEN=(.090,.500,.300);GRAY=(.34,.34,.34);PURPLE=(.42,.24,.57)
def apply():
 chosen=next((name for name in ['Times New Roman','Liberation Serif','DejaVu Serif'] if any(f.name==name for f in fm.fontManager.ttflist)),'DejaVu Serif')
 font=fm.findfont(fm.FontProperties(family=chosen),fallback_to_default=True)
 plt.rcParams.update({'font.family':chosen,'font.size':8.5,'font.weight':'bold','axes.labelsize':9,'axes.labelweight':'bold','axes.linewidth':1.05,'legend.fontsize':7.8,'legend.frameon':False,'lines.linewidth':1.7,'mathtext.fontset':'custom','mathtext.rm':chosen,'mathtext.it':chosen+':italic','mathtext.bf':chosen+':bold','axes.prop_cycle':cycler(color=[BLUE,RED,GREEN,GRAY,PURPLE]),'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True,'savefig.dpi':1200})
 return font
