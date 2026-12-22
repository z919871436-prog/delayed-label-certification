"""Plot the saved descriptive means. Run evidence/check_appendices.py first."""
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
tag='figureE1'
title='Post hoc subset of comparisons with a rising upper bound'
fig,axes=plt.subplots(1,2,figsize=(5.5,3.1),facecolor='white',sharey=True)
fig.subplots_adjust(left=.19,right=.992,bottom=.17,top=.706,wspace=.11)
colors=['#255C86','#B14D21']
fields=['evidence','resolved','unresolved','net']
for i,(ax,cut) in enumerate(zip(axes,['Cost','Quantile'])):
    ax.text(0,1.111,'ab'[i],weight='bold',fontsize=11,ha='left',va='center',transform=ax.transAxes)
    ax.text(.54,1.111,cut+' threshold',weight='bold',fontsize=10,ha='center',va='center',transform=ax.transAxes)
    ax.set_xlim(-71,161);ax.set_ylim(-.46,3.5)
    ax.set_xticks([-40,0,40,80,120]);ax.set_yticks([0,1,2,3],['Net change','Unresolved','Resolved','Disclosure'])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=3)
    ax.tick_params(axis='x',length=2.5,width=.65,pad=3)
    ax.axhline(.5,lw=.65,color='#B4C3CB',zorder=0)
    ax.axvline(0,lw=.8,color='#728491',zorder=1)
    for j,start in enumerate([25,50]):
        raw=[r for r in rows if r['threshold']==cut and int(r['start'])==start]
        assert len(raw)==1
        row=raw[0]
        assert int(row['net'])==sum(int(row[k]) for k in fields[:3])
        for h,field in enumerate(fields):
            x=int(row[field])/int(row['cases'])
            y=3-h+.19*(1-2*j)
            if h==3:
                ax.plot(x,y,marker=['o','s'][j],color=colors[j],ms=4,ls='none')
            else:
                ax.barh(y,x,height=.265,color=colors[j],edgecolor='none')
            ax.annotate(('%+.1f'%x).replace('-','−'),(x,y),xytext=((1 if x>0 else -1)*(4 if h==3 else 2.3),0),
                textcoords='offset points',va='center',ha='left' if x>0 else 'right',color=colors[j],fontsize=9.5)
fig.text(.594,.043,'Mean change in upper bound',ha='center',va='center',fontsize=10)
fig.text(.5,.966,'Only pairs with a rising upper bound (post hoc)',ha='center',va='center',weight='bold',fontsize=10.5,color=ink)
fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,['25% to 50%  (a: 160, b: 196)','50% to 75%  (a: 79, b: 118)'])],
           loc='center',bbox_to_anchor=(.525,.875),ncol=2,columnspacing=1.6,handlelength=1.2,handletextpad=.55,borderaxespad=0)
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
