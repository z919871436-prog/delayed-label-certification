"""Plot the saved descriptive means. Run evidence/check_results.py first."""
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
with (OUT/Path(__file__).with_suffix('.csv').name).open(encoding='utf-8',newline='') as f:
    rows=list(csv.DictReader(f))
ink='#1B3346'
grid='#DAE2E7'
mpl.rcParams.update({
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':9.5, 'axes.labelsize':10, 'xtick.labelsize':9.5, 'ytick.labelsize':9.5,
    'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#586E7B','axes.linewidth':.65,'xtick.color':ink,'ytick.color':ink,
    'axes.labelcolor':ink,'text.color':ink,'svg.hashsalt':'return-plots'
})
tag='figure4'
title='Audit interval widths across five block return quotas'
fig,axes=plt.subplots(1,2,figsize=(5.5,2.5),facecolor='white',sharey=True)
fig.subplots_adjust(left=.133,right=.98,bottom=.228,top=.738,wspace=.135)
colors=['#4C608A','#007466']
for i,(ax,cut) in enumerate(zip(axes,['Cost','Quantile'])):
    ax.text(-.035,1.135,'ab'[i],weight='bold',fontsize=11,ha='left',va='center',transform=ax.transAxes)
    ax.text(.5,1.135,cut+' threshold',weight='bold',fontsize=10,ha='center',va='center',transform=ax.transAxes)
    ax.set_axisbelow(True)
    ax.set_xlim(-4,104);ax.set_ylim(-14,345)
    ax.set_xticks([0,25,50,75,100]);ax.set_yticks([0,100,200,300])
    ax.tick_params(length=2.5,pad=3,width=.65)
    ax.grid(axis='y',color=grid,linewidth=.55)
    for j,policy in enumerate(['Fixed','Refitted']):
        raw=sorted([r for r in rows if r['threshold']==cut and r['policy']==policy],key=lambda x:int(x['returned']))
        x=[int(r['returned']) for r in raw];y=[int(r['width_sum'])/int(r['cases']) for r in raw]
        assert x==[0,25,50,75,100] and min(y)==0
        ax.plot(x,y,lw=1.5,ls=['--','-'][j],marker=['s','o'][j],ms=[4.8,3.5][j],
           mec=colors[j],mew=[1,.45][j],mfc=['white',colors[j]][j],color=colors[j],label=policy)
axes[0].set_ylabel('Mean interval width',labelpad=4)
fig.text(.554,.057,'Blocks returned (%)',ha='center',va='center',fontsize=10)
fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.554,.942),
           ncol=2,columnspacing=2,handlelength=2.35,handletextpad=.55,borderaxespad=0)
fig.canvas.draw()
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    boxes=[ax.get_window_extent().bounds for ax in axes]
    assert all(abs(boxes[0][k]-boxes[1][k])*72/fig.dpi<1.5 for k in (1,2,3))
else:
    require_matplotlib_panel_alignment(fig,axes=list(axes),panel_ids=['a','b'],
        json_out=str(QA/(tag+'.alignment.json')),overlay_svg=str(QA/(tag+'.alignment.svg')),
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
fig.savefig(OUT/(tag+'.pdf'),metadata={'CreationDate':None,'Title':title})
fig.savefig(OUT/(tag+'.svg'),metadata={'Date':None})
fig.savefig(QA/(tag+'.png'),dpi=600)
plt.close(fig)
