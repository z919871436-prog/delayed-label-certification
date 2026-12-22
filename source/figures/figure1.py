"""Exact five-record illustration of a fixed-decision audit and a refit."""
from itertools import product
from collections import Counter
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT=Path(__file__).resolve().parent
QA=OUT.parent.parent/'qa'
QA.mkdir(exist_ok=True,parents=True)
ink='#1B3346'
grid='#DAE2E7'
mpl.rcParams.update({
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':9.5, 'axes.labelsize':10, 'xtick.labelsize':9.5, 'ytick.labelsize':9.5,
    'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#586E7B','axes.linewidth':.65,'xtick.color':ink,'ytick.color':ink,
    'axes.labelcolor':ink,'text.color':ink,'svg.hashsalt':'five-records'
})

baseline=(1,1,1,0,0)
initial=(0,0,0,0,0)
refit=(0,0,0,1,1)
def loss(actions,errors):
    return sum(5*err if release else 1 for release,err in zip(actions,errors))
def enumerate_losses(actions,n_revealed):
    result=Counter()
    for tail in product((0,1),repeat=5-n_revealed):
        errors=(1,)*n_revealed+tail
        result[loss(actions,errors)-loss(baseline,errors)]+=1
    return result
stages=[('Initial audit',initial,1),('One more label',initial,2),('After refitting',refit,2)]
teal='#00665E'
rust='#AC461D'
blue='#466881'
fig,ax=plt.subplots(figsize=(5.5,2.11),facecolor='white')
fig.subplots_adjust(left=.238,right=.984,bottom=.263,top=.79)
ax.set_xlim(-15.0,3.0)
ax.set_ylim(-.5,2.5)
ax.set_yticks([2,1,0],[s[0] for s in stages])
ax.set_xticks(list(range(-14,3,2)))
ax.tick_params(axis='x',width=.65,length=2.8,pad=3.2)
ax.tick_params(axis='y',length=0,pad=7.5)
ax.spines['left'].set_visible(False)
ax.axvline(0,color='#3C4A55',lw=.9,ls=(0,(3,2)),zorder=1)
for y in (1.5,.5):
    ax.axhline(y,lw=.6,color=grid,zorder=0)
with (OUT/'figure1.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['stage','decisions','observed_errors','loss_difference','configurations','upper_bound'])
    for y,(name,dec,n) in zip([2,1,0],stages):
        hist=enumerate_losses(dec,n)
        top=max(hist)
        for value in sorted(hist):
            w.writerow([name,''.join(map(str,dec)),n,value,hist[value],top])
            if value!=top:
                ax.plot(value,y,'o',ms=6.2,mec=blue,mew=1.25,mfc='white',zorder=2)
            else:
                color=teal if top<0 else rust
                ax.plot(value,y,marker='D',ms=6.2,mec=color,mew=.6,mfc=color,zorder=2)
                ax.annotate(('%+d'%value).replace('-','−'),(value,y),xytext=(7.1,0),
                     va='center',ha='left',textcoords='offset points',fontsize=10.5,weight='bold',color=color)
ax.set_xlabel('Total loss difference (candidate minus baseline)',labelpad=5.3)
handles=[Line2D([],[],marker='o',ms=6.2,mec=blue,mew=1.25,mfc='white',ls='none',label='Other possible values'),
         Line2D([],[],marker='D',ms=6.2,color=teal,ls='none',label='Saving guaranteed'),
         Line2D([],[],marker='D',ms=6.2,color=rust,ls='none',label='Saving uncertain')]
fig.legend(handles=handles,ncol=3,bbox_to_anchor=(.50,.921),loc='center',handletextpad=.28,
           columnspacing=1.28,handlelength=1.3,borderaxespad=0)
fig.canvas.draw()
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    print('Single axes. External alignment audit not installed.')
else:
    require_matplotlib_panel_alignment(fig, json_out=str(QA/'figure1.alignment.json'),
        overlay_svg=str(QA/'figure1.alignment.svg'), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, strict=True)
fig.savefig(OUT/'figure1.pdf', metadata={'CreationDate':None, 'Title':'Possible loss differences for the same five predictions'})
fig.savefig(OUT/'figure1.svg', metadata={'Date':None})
fig.savefig(QA/'figure1.png', dpi=600)
plt.close(fig)
