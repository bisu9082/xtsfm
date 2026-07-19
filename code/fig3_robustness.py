"""Fig 3 - operator-agnostic robustness forest plot with seed-blocked 95% CI.
Includes TimeSHAP (KernelSHAP estimator) from results_extra.json."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
d=json.load(open("results_robustness.json"))
neutral=["interp","noise","carry"]
methods=["native_shap","mean_shap","zero_shap","occlusion","grad_input","IG","random"]
nice={"IG":"IG","grad_input":"Grad×Input","native_shap":"native-SHAP","zero_shap":"zero-SHAP",
      "mean_shap":"mean-SHAP","occlusion":"Occlusion","random":"Random","timeshap":"TimeSHAP"}
fam={"native_shap":"Shapley","mean_shap":"Shapley","zero_shap":"Shapley","grad_input":"Gradient",
     "IG":"Gradient","occlusion":"Occlusion","random":"Random","timeshap":"Shapley"}
FCOL={"Shapley":"#6b46c1","Gradient":"#2b6cb0","Occlusion":"#dd6b20","Random":"#a0aec0"}
INK="#1a202c"; MUTE="#718096"
PS={m:np.mean(np.array([d[o][m] for o in neutral]),axis=0) for m in methods}
try:
    ex=json.load(open("results_extra.json"))["timeshap_faith"]
    PS["timeshap"]=np.mean(np.array([ex[o] for o in neutral]),axis=0)
    methods=["native_shap","timeshap","mean_shap","zero_shap","occlusion","grad_input","IG","random"]
except Exception:
    pass
Mat=np.array([PS[m] for m in methods]); seed_mean=Mat.mean(0); grand=Mat.mean()
cent={m:PS[m]-seed_mean+grand for m in methods}
rng=np.random.default_rng(0); B=10000; nS=Mat.shape[1]; stat={}
for m in methods:
    pt=float(PS[m].mean()); boot=np.array([cent[m][rng.integers(0,nS,nS)].mean() for _ in range(B)])
    lo,hi=np.percentile(boot,[2.5,97.5]); stat[m]=(pt,float(lo),float(hi))
order=sorted(methods,key=lambda m:-stat[m][0])
lead=[m for m in order if m!="random"][:6]  # top non-random cluster
band_lo=max(stat[m][1] for m in lead); band_hi=min(stat[m][2] for m in lead)
fig=plt.figure(figsize=(5.9,3.8)); ax=fig.add_axes([0.21,0.15,0.74,0.64])
ax.axvspan(band_lo,band_hi,color="#edf2f7",zorder=0)
ax.text((band_lo+band_hi)/2,-0.75,"leading cluster\n95% CIs overlap",fontsize=6.6,color=MUTE,ha="center",va="center",linespacing=0.95)
for i,m in enumerate(order):
    pt,lo,hi=stat[m]; c=FCOL[fam[m]]
    ax.plot([lo,hi],[i,i],"-",color=c,lw=1.8,solid_capstyle="round",zorder=2,alpha=0.9)
    ax.plot([lo,lo],[i-0.12,i+0.12],"-",color=c,lw=1.3); ax.plot([hi,hi],[i-0.12,i+0.12],"-",color=c,lw=1.3)
    ax.plot(pt,i,"o",color=c,ms=7,zorder=3,markeredgecolor="white",markeredgewidth=0.8)
    ax.text(hi+0.006,i,f"{pt:.3f}",color=INK,fontsize=6.6,va="center",ha="left")
ax.set_yticks(range(len(order))); ax.set_yticklabels([nice[m] for m in order],fontsize=8); ax.invert_yaxis()
ax.set_xlim(0.36,0.94); ax.set_ylim(len(order)-0.3,-1.5)
ax.set_xlabel("operator-agnostic robust faithfulness  (mean over neutral operators)",fontsize=7.6)
for s in ("top","right","left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.grid(axis="x",color="#edf2f7",lw=0.7,zorder=-1)
leg=[Patch(facecolor=FCOL[f],edgecolor="none",label=f) for f in ["Shapley","Gradient","Occlusion","Random"]]
ax.legend(handles=leg,loc="lower center",bbox_to_anchor=(0.5,1.02),ncol=4,fontsize=7.0,frameon=False,handletextpad=0.4,columnspacing=1.4)
fig.text(0.575,0.965,"Operator-agnostic robustness (12 seeds)",fontsize=9,ha="center",va="top",fontweight="bold")
fig.savefig("Fig_robustness.png",dpi=400,bbox_inches="tight",facecolor="white")
print("saved Fig_robustness.png");
for m in order: print(f"{nice[m]:12s} {stat[m][0]:.3f} [{stat[m][1]:.3f},{stat[m][2]:.3f}]")
