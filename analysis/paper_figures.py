"""Figs. 5-8 of the paper from results/paper_table.csv and results/review3_trials.csv.
Usage: python3 paper_figures.py [results_dir] [output_dir]"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
import statsmodels.api as sm
BLUE,LBLUE,GRAY,INK,RED,ORANGE="#2a6fdb","#9dbcf0","#8a8a8a","#222222","#b8322a","#c96a14"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":0.6,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":600,"pdf.fonttype":42})
import os, sys
D0 = sys.argv[1] if len(sys.argv) > 1 else 'results'; OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'; os.makedirs(OUT, exist_ok=True)
X=pd.read_csv(os.path.join(D0,'paper_table.csv')); M=pd.read_csv(os.path.join(D0,'review3_trials.csv')).rename(columns={'ta_ent4':'ta_entropy_K4','ta_res4':'ta_rigid_resid_K4'})
dr=X[X.dd].copy()
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
def grid(a): a.grid(axis="y",color="#e6e6e6",lw=0.5); a.set_axisbelow(True)
# ---------- Fig 5 detection
fig,ax=plt.subplots(1,3,figsize=(7.1,2.35),gridspec_kw={"width_ratios":[1.15,1,1.25]})
a=ax[0]; xs=np.linspace(0.8,2.9,200)
for k,col,lab in (("3",BLUE,"$k=3$"),("5",GRAY,"$k=5$")):
    y=X["ta"+k].notna().astype(int); m=sm.Logit(y,sm.add_constant(X.F)).fit(disp=0)
    p=m.predict(sm.add_constant(xs)); a.plot(xs,p,color=col,lw=1.4,label=lab)
    a.scatter(X.F,y+(0.03 if k=="3" else -0.03),s=6,color=col,alpha=.5,lw=0)
a.set_xlabel("Grip force at release onset (N)"); a.set_ylabel("Alarm probability"); a.set_ylim(-0.08,1.08)
a.legend(frameon=False,fontsize=6.5,loc="center right"); a.set_title("(a)",loc="left",fontsize=8,fontweight="bold")
a=ax[1]; tg=sorted(X.target.unique()); w=0.36
for j,(k,col) in enumerate((("5",GRAY),("3",BLUE))):
    f=X.groupby("target")["ta"+k].apply(lambda s:(s.notna().sum(),len(s)))
    r=[100*a_/b_ for a_,b_ in f]; lo=[100*wil(a_,b_)[0] for a_,b_ in f]; hi=[100*wil(a_,b_)[1] for a_,b_ in f]
    xpos=np.arange(len(tg))+(j-.5)*w
    a.bar(xpos,r,w*0.9,color=col,label=f"$k={k}$"); a.errorbar(xpos,r,yerr=[np.array(r)-lo,np.array(hi)-r],fmt="none",ecolor=INK,lw=0.6,capsize=1.5)
a.set_xticks(range(len(tg))); a.set_xticklabels([f"{t:g}" for t in tg]); a.set_xlabel("Grip target (N)"); a.set_ylabel("Alarm rate (%)"); a.set_ylim(0,112)
a.legend(frameon=False,fontsize=6.5,loc="upper left",ncol=2); a.set_title("(b)",loc="left",fontsize=8,fontweight="bold")
a=ax[2]; ds=sorted(X.diameter_mm.unique())
for j,(k,col) in enumerate((("5",GRAY),("3",BLUE))):
    f=X.groupby("diameter_mm")["ta"+k].apply(lambda s:100*s.notna().mean())
    a.plot(ds,f.values,"-o",ms=3,lw=1.1,color=col,label=f"$k={k}$"); a.axhline(100*X["ta"+k].notna().mean(),color=col,lw=0.7,ls="--")
a.set_xlabel("Grape diameter (mm)"); a.set_ylabel("Alarm rate (%)"); a.set_ylim(0,112); a.set_xticks(ds[::1]); a.tick_params(axis='x',labelsize=6.5)
a.legend(frameon=False,fontsize=6.5,loc="upper left",ncol=2); a.set_title("(c)",loc="left",fontsize=8,fontweight="bold")
for x in ax: grid(x)
fig.tight_layout(w_pad=1.0); [fig.savefig(f"{OUT}/fig_detection.{e}",bbox_inches="tight") for e in ("pdf","png")]
# ---------- Fig 6 warning
fig,ax=plt.subplots(1,2,figsize=(7.1,2.3),gridspec_kw={"width_ratios":[1.3,1]})
a=ax[0]
for k,col,yy in (("3",BLUE,1.0),("5",GRAY,0.5)):
    l=(dr.t_drop-dr["ta"+k]).dropna(); a.scatter(l,yy+np.random.default_rng(1).uniform(-.12,.12,len(l)),s=9,color=col,alpha=.75,lw=0)
    a.plot([l.median()]*2,[yy-.2,yy+.2],color=INK,lw=1.4)
    a.text(0.2,yy+.27,f"$k={k}$: {int((l>=1).sum())}/96 drops warned $\\geq$1 s, median {l[l>=1].median():.1f} s",fontsize=6.5,va="center",ha="left",color=INK)
a.axvline(1,color=GRAY,lw=0.7,ls=":"); a.set_yticks([]); a.set_ylim(0.2,1.45); a.set_xlim(-0.5,27)
a.spines["left"].set_visible(False); a.set_xlabel("Alarm lead before the drop (s)"); a.set_title("(a)",loc="left",fontsize=8,fontweight="bold")
a=ax[1]
cam=(dr.t_loosen+dr["on_0.3"]); cl=(dr.t_drop-cam); cl=cl[cl>0]
items=[("Camera 0.3 mm",cl,ORANGE),("Stick, $k=5$",(dr.t_drop-dr.ta5).dropna(),GRAY),("Stick, $k=3$",(dr.t_drop-dr.ta3).dropna(),BLUE)]
for i,(lab,v,col) in enumerate(items):
    a.scatter(v,np.full(len(v),i)+np.random.default_rng(2).uniform(-.15,.15,len(v)),s=8,color=col,alpha=.7,lw=0)
    a.plot([v.median()]*2,[i-.28,i+.28],color=INK,lw=1.4)
a.set_xscale("symlog",linthresh=1); a.set_yticks(range(3)); a.set_yticklabels([f"{l} (n={len(v)})" for l,v,_ in items],fontsize=6.5)
a.set_xlabel("Lead before the drop (s)"); a.set_xlim(0,40); a.set_title("(b)",loc="left",fontsize=8,fontweight="bold")
for x in ax: x.grid(axis="x",color="#e6e6e6",lw=0.5); x.set_axisbelow(True)
fig.tight_layout(w_pad=1.5); [fig.savefig(f"{OUT}/fig_warning_accuracy.{e}",bbox_inches="tight") for e in ("pdf","png")]
# ---------- Fig 7 sensitivity
fig,ax=plt.subplots(1,3,figsize=(7.1,2.4),gridspec_kw={"width_ratios":[1.05,1,1.25]})
ks=[("5",5.0),("4",4.0),("3",3.0),("2",2.0),("1",1.5)]; cols=["#0b3d91","#1f5fc4","#2a6fdb","#6f9ee8","#a9c4f0"]
a=ax[0]
for (kc,kv),col in zip(ks,cols):
    a.plot(tg,[100*X[X.target==t]["ta"+kc].notna().mean() for t in tg],"-o",ms=3,lw=1.2,color=col,label=f"$k={kv:g}$")
a.set_xticks(tg); a.set_xlabel("Grip target (N)"); a.set_ylabel("Alarm rate (%)"); a.set_ylim(0,105)
a.legend(frameon=False,fontsize=6,loc="lower right",ncol=2,columnspacing=.8); a.set_title("(a)",loc="left",fontsize=8,fontweight="bold")
a=ax[1]; kv=[v for _,v in ks]
wr=[100*((dr.t_drop-dr["ta"+kc])>=1).mean() for kc,_ in ks]; fa=[100*X["hold_fa"+kc].mean() for kc,_ in ks]
a.plot(kv,wr,"-o",ms=3,lw=1.3,color=BLUE,label="drops warned ≥1 s"); a.plot(kv,fa,"-s",ms=3,lw=1.3,color=INK,label="holds with false alarm")
a.axvline(5,color=GRAY,lw=.7,ls=":"); a.axvline(3,color=GRAY,lw=.7,ls=":")
a.invert_xaxis(); a.set_ylim(-3,105); a.set_xlabel("Noise multiplier $k$"); a.set_ylabel("Trials (%)")
a.legend(frameon=False,fontsize=6,loc="center",bbox_to_anchor=(.55,.28)); a.set_title("(b)",loc="left",fontsize=8,fontweight="bold")
a=ax[2]
V=[("default",44,69),("$c_\\mathcal{M}$ 0.067",42,64),("$c_\\mathcal{M}$ 0.133",42,70),("$\\beta$ 0.2",44,69),("$\\beta$ 0.4",44,69),
   ("$u_{\\min}$ 0.25 px",47,77),("$u_{\\min}$ 0.10 px",53,81),("$T_c$ 0.10 s",51,74),("$T_c$ 0.50 s",37,65),("$N_{\\mathrm{ref}}$ 12",57,68),("$N_{\\mathrm{ref}}$ 48",36,65)]
y=np.arange(len(V))[::-1]
a.barh(y+.18,[v[2] for v in V],.34,color=BLUE,label="$k=3$"); a.barh(y-.18,[v[1] for v in V],.34,color=GRAY,label="$k=5$")
a.set_yticks(y); a.set_yticklabels([v[0] for v in V],fontsize=6.5); a.set_xlabel("Drops warned ≥1 s (of 96)"); a.set_xlim(0,96)
a.legend(frameon=False,fontsize=6,loc="lower right"); a.set_title("(c)",loc="left",fontsize=8,fontweight="bold")
a.grid(axis="x",color="#e6e6e6",lw=.5); a.set_axisbelow(True)
for x in ax[:2]: grid(x)
fig.tight_layout(w_pad=1.0); [fig.savefig(f"{OUT}/fig_blind_zone.{e}",bbox_inches="tight") for e in ("pdf","png")]
# ---------- Fig 8 tracking
D=dr.merge(M[['trial','ta_entropy_K4','ta_rigid_resid_K4']],on='trial')
fig,ax=plt.subplots(1,4,figsize=(7.1,2.0),sharex=True,sharey=True)
for a,(c,lab,col) in zip(ax,[("ta3","Stick fraction, $k=3$",BLUE),("ta5","Stick fraction, $k=5$",GRAY),("ta_entropy_K4","Entropy, 4$\\sigma$",ORANGE),("ta_rigid_resid_K4","Rigid-fit residual, 4$\\sigma$",INK)]):
    m=(D.t_drop-D[c]>=1); xa=(D.t_drop-D.t_loosen)[m]; ya=(D[c]-D.t_loosen)[m]
    a.scatter(xa,ya,s=7,color=col,alpha=.75,lw=0); a.plot([0,60],[0,60],color=GRAY,lw=.7,ls="--")
    a.set_title(f"{lab}\n$\\rho$ = {stats.spearmanr(xa,ya)[0]:.2f}, n = {m.sum()}",fontsize=6.8); grid(a)
ax[0].set_ylabel("Alarm time from\nrelease onset (s)"); 
for a in ax: a.set_xlabel("Drop time (s)"); a.set_xlim(0,62); a.set_ylim(0,62)
fig.tight_layout(w_pad=.6); [fig.savefig(f"{OUT}/fig_tracking.{e}",bbox_inches="tight") for e in ("pdf","png")]
print("wrote Figs. 5-8 to", OUT)
