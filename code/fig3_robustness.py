"""Fig 3 - operator-agnostic robustness forest plot with seed-blocked 95% CI.
Includes TimeSHAP (KernelSHAP estimator) from results_extra.json."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse, os
_ap=argparse.ArgumentParser()
_ap.add_argument("--extraops", default="../results/results_extraops48.json",
                 help="extra_operators.py output (7 methods x 6 operators x seeds)")
_ap.add_argument("--extra", default="../results/results_extra_48_ns3000.json",
                 help="extra_baselines.py output (TimeSHAP-style row)")
_ap.add_argument("--out", default=None, help="output PNG path")
_a=_ap.parse_args()

def _load(extraops_path, extra_path=None):
    """Return {operator: {method: [per-seed values]}} from the files the paper names."""
    eo=json.load(open(extraops_path))
    per={}
    for r in eo["per_seed"]:
        for m,d in r["faith"].items():
            for op,v in d.items(): per.setdefault(op,{}).setdefault(m,[]).append(float(v))
    if extra_path and os.path.exists(extra_path):
        ex=json.load(open(extra_path))
        for op,v in ex["timeshap_faith"].items(): per.setdefault(op,{})["timeshap"]=[float(x) for x in v]
    return per, eo["config"]
from matplotlib.patches import Patch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
d,_cfg=_load(_a.extraops, _a.extra)
neutral=["interp","noise","carry"]
methods=["native_shap","mean_shap","zero_shap","occlusion","grad_input","IG","random"]
nice={"IG":"IG","grad_input":"Grad×Input","native_shap":"native-SHAP","zero_shap":"zero-SHAP",
      "mean_shap":"mean-SHAP","occlusion":"Occlusion","random":"Random","timeshap":"TimeSHAP"}
fam={"native_shap":"Shapley","mean_shap":"Shapley","zero_shap":"Shapley","grad_input":"Gradient",
     "IG":"Gradient","occlusion":"Occlusion","random":"Random","timeshap":"Shapley"}
FCOL={"Shapley":"#6b46c1","Gradient":"#2b6cb0","Occlusion":"#dd6b20","Random":"#a0aec0"}
INK="#1a202c"; MUTE="#718096"
PS={m:np.mean(np.array([d[o][m] for o in neutral]),axis=0) for m in methods}
if "timeshap" in d["interp"]:
    PS["timeshap"]=np.mean(np.array([d[o]["timeshap"] for o in neutral]),axis=0)
    methods=["native_shap","timeshap","mean_shap","zero_shap","occlusion","grad_input","IG","random"]
Mat=np.array([PS[m] for m in methods]); seed_mean=Mat.mean(0); grand=Mat.mean()
cent={m:PS[m]-seed_mean+grand for m in methods}
rng=np.random.default_rng(0); B=10000; nS=Mat.shape[1]; stat={}
for m in methods:
    pt=float(PS[m].mean()); boot=np.array([cent[m][rng.integers(0,nS,nS)].mean() for _ in range(B)])
    lo,hi=np.percentile(boot,[2.5,97.5]); stat[m]=(pt,float(lo),float(hi))
order=sorted(methods,key=lambda m:-stat[m][0])
# Group consecutive methods whose 95% CIs still share a common overlap.
# At 12 seeds the top six formed one such group; at 48 seeds they do not, so the
# grouping is computed from the data instead of being fixed at six.
groups=[]; cur=[]
for m in order:
    if m=="random":
        if len(cur)>1: groups.append(cur)
        cur=[]; continue
    trial=cur+[m]
    if max(stat[x][1] for x in trial) <= min(stat[x][2] for x in trial):
        cur=trial
    else:
        if len(cur)>1: groups.append(cur)
        cur=[m]
if len(cur)>1: groups.append(cur)
regions=[(max(stat[m][1] for m in g), min(stat[m][2] for m in g)) for g in groups]
# A method whose interval also reaches into another group's common region does not
# belong unambiguously to either, so it is left unshaded rather than assigned.
amb=set()
for gi,g in enumerate(groups):
    for m in g:
        for gj,(rlo,rhi) in enumerate(regions):
            if gj!=gi and stat[m][1]<=rhi and stat[m][2]>=rlo: amb.add(m)
groups=[[m for m in g if m not in amb] for g in groups]
groups=[g for g in groups if len(g)>1]
bands=[(max(stat[m][1] for m in g), min(stat[m][2] for m in g), g) for g in groups]
print("unambiguous bands:", [[nice[m] for m in g] for g in groups])
print("spans two bands  :", [nice[m] for m in amb])
fig=plt.figure(figsize=(5.9,3.8)); ax=fig.add_axes([0.21,0.15,0.74,0.64])
for bi,(blo,bhi,g) in enumerate(bands):
    ax.axvspan(blo,bhi,color="#edf2f7",zorder=0)
    lbl=("leading pair\nmutually unresolved" if bi==0 else "lower group\nmutually unresolved")
    ax.text((blo+bhi)/2,-0.62-0.62*bi,lbl,fontsize=6.3,color=MUTE,ha="center",va="center",linespacing=0.95)
for i,m in enumerate(order):
    pt,lo,hi=stat[m]; c=FCOL[fam[m]]
    ax.plot([lo,hi],[i,i],"-",color=c,lw=1.8,solid_capstyle="round",zorder=2,alpha=0.9)
    ax.plot([lo,lo],[i-0.12,i+0.12],"-",color=c,lw=1.3); ax.plot([hi,hi],[i-0.12,i+0.12],"-",color=c,lw=1.3)
    ax.plot(pt,i,"o",color=c,ms=7,zorder=3,markeredgecolor="white",markeredgewidth=0.8)
    ax.text(hi+0.006,i,f"{pt:.3f}",color=INK,fontsize=6.6,va="center",ha="left")
ax.set_yticks(range(len(order))); ax.set_yticklabels([nice[m] for m in order],fontsize=8); ax.invert_yaxis()
ax.set_xlim(0.33,1.03); ax.set_ylim(len(order)-0.3,-1.5)
ax.set_xlabel("operator-agnostic robust faithfulness  (mean over neutral operators)",fontsize=7.6)
for s in ("top","right","left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.grid(axis="x",color="#edf2f7",lw=0.7,zorder=-1)
leg=[Patch(facecolor=FCOL[f],edgecolor="none",label=f) for f in ["Shapley","Gradient","Occlusion","Random"]]
ax.legend(handles=leg,loc="lower center",bbox_to_anchor=(0.5,1.02),ncol=4,fontsize=7.0,frameon=False,handletextpad=0.4,columnspacing=1.4)
fig.text(0.575,0.965,"Operator-agnostic robustness (48 seeds)",fontsize=9,ha="center",va="top",fontweight="bold")
fig.savefig(_a.out or "Fig_robustness.png",dpi=400,bbox_inches="tight",facecolor="white")
print("saved", _a.out or "Fig_robustness.png");
for m in order: print(f"{nice[m]:12s} {stat[m][0]:.3f} [{stat[m][1]:.3f},{stat[m][2]:.3f}]")
