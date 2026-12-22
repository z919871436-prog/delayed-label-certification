"""Two exact systems of half-space cuts in the unit disk. No empirical data."""
from pathlib import Path
import math
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

OUT=Path(__file__).resolve().parent
QA=OUT.parent.parent/'qa'
QA.mkdir(exist_ok=True, parents=True)
mpl.rcParams.update({
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':9.5, 'axes.labelsize':10, 'xtick.labelsize':9.5, 'ytick.labelsize':9.5,
    'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
    'text.color':'#183647','svg.hashsalt':'shared-decisions'
})
cut=9/10
angles=[(-60,0,60),(0,0,0)]
ink='#2B4351'
teal='#00665E'
rust='#924225'
half=math.acos(cut)
assert 2*half<math.pi/3
fig,axes=plt.subplots(1,2,figsize=(5.5,2.28),facecolor='white')
fig.subplots_adjust(left=.045,right=.955,top=.855,bottom=.166,wspace=.27)
rows=[]
for ax, letter, heading, degrees, color, fill, count, bound in zip(
        axes, ('a','b'), ('Separate caps','Coincident caps'), angles,
        (teal,rust), ('#66C9B9','#EBA47F'), (1,3), ('−4','+4')):
    ax.set_aspect('equal',adjustable='box')
    ax.set_xlim(-1.20,1.20)
    ax.set_ylim(-1.035,1.035)
    ax.set_axis_off()
    ax.text(-.105,1.088,letter,transform=ax.transAxes,weight='bold',
            fontsize=11,ha='left',va='center')
    ax.text(.5,1.088,heading,transform=ax.transAxes,weight='bold',
            fontsize=10,ha='center',va='center')
    ax.add_patch(Circle((0,0),1,ec='none',fc='#F3F6F8'))
    # Draw coincident half-spaces once. The CSV records each row separately.
    for row,deg in enumerate(degrees,start=1):
        ang=math.radians(deg)
        rows.append([letter,row,deg,cut,math.cos(ang)/cut,math.sin(ang)/cut,
                     -1/cut,1/cut,count,bound.replace('−','-')])
    for deg in sorted(set(degrees)):
        mid=math.radians(deg)
        # Polygon approximates only the circular arc. Its chord is exact.
        arcs=[mid-half+2*half*i/320 for i in range(321)]
        pts=[(math.cos(u),math.sin(u)) for u in arcs]
        ax.add_patch(Polygon(pts,closed=True,fc=fill,ec='none'))
        ax.plot([0,cut*math.cos(mid)],[0,cut*math.sin(mid)],color='#8496A0',
                lw=.75,ls=(0,(2.5,2.2)))
        ax.plot(*zip(pts[0],pts[-1]),color=color,lw=1.45,
                solid_capstyle='round')
    ax.add_patch(Circle((0,0),1,fill=False,ec=ink,lw=1.02,zorder=4))
    ax.plot(0,0,'o',ms=3.5,mec=ink,mfc=ink,zorder=5)
    label = 'At most 1 release' if count==1 else 'Up to 3 releases'
    ax.text(.5,-.118,label+'     U* = '+bound,ha='center',va='center',
            transform=ax.transAxes,color=color,fontsize=9.6,weight='bold')
with (OUT/'figure3.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['panel','row','angle_deg','chord_distance','feature_1','feature_2',
                'score_min','score_max','max_simultaneous','joint_upper'])
    w.writerows(rows)
fig.canvas.draw()
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    # Standalone replay without the optional audit package.
    boxes=[ax.get_window_extent().bounds for ax in axes]
    assert all(abs(boxes[0][k]-boxes[1][k])*72/fig.dpi<1.5 for k in (1,2,3))
    print('Local geometry checked. External panel auditor unavailable.')
else:
    require_matplotlib_panel_alignment(fig,axes=list(axes),panel_ids=['a','b'],
        json_out=str(QA/'figure3.alignment.json'),overlay_svg=str(QA/'figure3.alignment.svg'),
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
fig.savefig(OUT/'figure3.pdf',metadata={'CreationDate':None,'Title':'Joint release regions with equal score intervals'})
fig.savefig(OUT/'figure3.svg',metadata={'Date':None})
fig.savefig(QA/'figure3.png',dpi=600)
plt.close(fig)
