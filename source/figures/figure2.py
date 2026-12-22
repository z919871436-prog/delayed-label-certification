"""Exact two-group example. Run from any directory with Python and matplotlib.
Install the optional panel audit utility on PYTHONPATH for the publication audit.
"""
from pathlib import Path
from fractions import Fraction as Q
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

OUT = Path(__file__).resolve().parent
QA = OUT.parent.parent / 'qa'
QA.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9.5, 'axes.labelsize': 10, 'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5, 'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': 0.75, 'axes.edgecolor': '#334454', 'text.color': '#203543',
    'axes.labelcolor':'#203543', 'xtick.color':'#334454', 'ytick.color':'#334454',
    'legend.frameon': False, 'svg.hashsalt': 'two-group-tradeoff'
})
# A row stores the actions, not a sample from a randomized policy.
def point(first, second):
    B = (3*first + second) * Q(1, 2)
    W = (first + 4*second) * Q(1, 2)
    return ((B - W)/2, B)

policies = [(0, 0), (1, 0), (1, 1), (0, 1), (1, Q(2, 3))]
points = [point(*p) for p in policies]
assert points == [(0,0), (Q(1,2),Q(3,2)), (Q(-1,4),2), (Q(-3,4),Q(1,2)), (0,Q(11,6))]
with (OUT / "figure2.csv").open('w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['switch_group_1','switch_group_2','audit_margin','expected_loss_reduction'])
    writer.writerows([(*p, *xy) for p,xy in zip(policies,points)])
none, first, both, second, edge = [tuple(map(float,p)) for p in points]
teal, rust, ink = '#00685F', '#9A482A', '#364E5F'
fig, ax = plt.subplots(figsize=(5.50,2.32), facecolor='white')
fig.subplots_adjust(left=.121, right=.978, top=.97, bottom=.247)
ax.set_xlim(-.84,.59)
ax.set_ylim(-.08,2.36)
ax.set_xticks([-.75,-.50,-.25,0,.25,.50], ['−0.75','−0.50','−0.25','0','0.25','0.50'])
ax.set_yticks([0,.5,1,1.5,2], ['0','0.5','1','1.5','2'])
ax.tick_params(length=3, width=.75, pad=3)
xlabel = ax.set_xlabel('Expected audit margin, G', labelpad=3)
ax.set_ylabel('Expected loss reduction, B', labelpad=4)
ax.add_patch(Polygon([none,first,both,second], closed=True, lw=.9,
                     facecolor='#E7EDF0', edgecolor='#758993',zorder=1))
ax.axvline(0, lw=.85, color='#677B87', ls=(0,(2,2)), zorder=2)
ax.plot(*zip(both,edge), lw=1.7, color=rust, ls=(0,(4,2)), zorder=3)
ax.plot(*zip(edge,first), lw=2.6, color=teal, solid_capstyle='round', zorder=3)
for p in [both,second,none]:
    ax.plot(*p,'o',ms=5.1,mec='white',mew=.65,mfc=ink,zorder=4)
ax.plot(*first,'o',ms=6.2,mec='white',mew=.7,mfc=teal,zorder=5)
ax.plot(*edge,'D',ms=5.3,mec=teal,mew=1.3,mfc='white',zorder=5)
ax.text(-.278,2.035,'Both groups',ha='right',va='bottom',color=ink)
ax.text(-.802,1.20,'Group 2 only',ha='left',va='bottom',color=ink)
ax.text(.113,.035,'Neither group',ha='left',va='bottom',color=ink)
ax.text(.562,1.66,'Group 1 only',ha='right',va='bottom',color=ink)
ax.text(.025,2.025,'Group 1 and 2/3 of group 2',ha='left',va='bottom',color=teal)
# Use a separately positioned, editable subscript to keep pi above 9 pt.
fig.canvas.draw()
bounds = xlabel.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
fig.text(bounds.x1 + 0.35/72/fig.get_figwidth(), bounds.y0 - 2.0/72/fig.get_figheight(),
         'π', fontsize=9.5, fontstyle='italic', ha='left', va='bottom')
fig.canvas.draw()
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    print('Single axes. External alignment audit not installed.')
else:
    require_matplotlib_panel_alignment(fig, json_out=str(QA/'figure2.alignment.json'),
        overlay_svg=str(QA/'figure2.alignment.svg'), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, strict=True)
fig.savefig(OUT/'figure2.pdf', metadata={'CreationDate':None, 'Title':'Loss reduction and audit margin'})
fig.savefig(OUT/'figure2.svg', metadata={'Date':None})
fig.savefig(QA/'figure2.png', dpi=600)
plt.close(fig)
