"""Fig 2 - operator-circularity: (a) method x operator heatmap, (b) native-vs-neutral dumbbell."""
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
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
SERIF={"fontfamily":"DejaVu Serif","fontweight":"bold"}
d,_cfg=_load(_a.extraops)
ops=["native","interp","noise","carry"]; neutral=["interp","noise","carry"]
order=["IG","grad_input","native_shap","zero_shap","mean_shap","occlusion","random"]
nice={"IG":"IG","grad_input":"Grad×Input","native_shap":"native-SHAP","zero_shap":"zero-SHAP",
      "mean_shap":"mean-SHAP","occlusion":"Occlusion","random":"Random"}
mean_faith={m:{o:float(np.mean(d[o][m])) for o in ops} for m in order}
robust={m:float(np.mean([np.mean(d[o][m]) for o in neutral])) for m in order}
native_op={m:mean_faith[m]["native"] for m in order}
INK="#1a202c"; MUTE="#718096"; C_NAT="#6b46c1"; RED="#e53e3e"
fig=plt.figure(figsize=(7.6,4.3))
# (a) heatmap
axa=fig.add_axes([0.10,0.135,0.42,0.72])
M=np.array([[mean_faith[m][o] for o in ops] for m in order])
im=axa.imshow(M,cmap="magma",aspect="auto",vmin=M.min(),vmax=M.max())
axa.set_xticks(range(4)); xtl=axa.set_xticklabels(["native\n(circular)","interp","noise","carry"],fontsize=7.4)
xtl[0].set_color(RED); xtl[0].set_fontweight("bold")
axa.set_yticks(range(len(order))); axa.set_yticklabels([nice[m] for m in order],fontsize=7.4)
for i,m in enumerate(order):
    if m=="native_shap": axa.get_yticklabels()[i].set_color(C_NAT); axa.get_yticklabels()[i].set_fontweight("bold")
for sp in axa.spines.values(): sp.set_visible(False)
axa.tick_params(length=0)
for i in range(len(order)):
    for j in range(4):
        v=M[i,j]; tc="white" if v<M.min()+0.55*(M.max()-M.min()) else "#1a1a1a"
        axa.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=6.6,color=tc)
ri=order.index("native_shap")
axa.add_patch(Rectangle((-0.5,ri-0.5),1,1,fill=False,edgecolor=RED,lw=2.0,zorder=5))
axa.plot([0.5,0.5],[-0.5,6.5],color="white",lw=1.6)
axa.set_xlabel("evaluation / deletion operator",fontsize=7.6,labelpad=2)
cax=fig.add_axes([0.523,0.135,0.013,0.68]); cb=fig.colorbar(im,cax=cax); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6,length=2); fig.text(0.5295,0.845,"faithfulness",fontsize=6.2,ha="center",va="bottom",color=INK)
fig.text(0.03,0.955,"a",**SERIF,fontsize=13,va="top"); fig.text(0.31,0.955,"Faithfulness by operator",fontsize=8.8,ha="center",va="top",fontweight="bold")
# (b) dumbbell
axb=fig.add_axes([0.675,0.135,0.30,0.66]); C_CIRC="#e53e3e"; C_ROB="#2b6cb0"
for i,m in enumerate(order):
    na=native_op[m]; ro=robust[m]
    axb.plot([na,ro],[i,i],"-",color="#cbd5e0",lw=2.4,zorder=1,solid_capstyle="round")
    axb.plot(na,i,"o",color=C_CIRC,ms=7.5,zorder=3); axb.plot(ro,i,"o",color=C_ROB,ms=7.5,zorder=3)
axb.set_yticks(range(len(order))); axb.set_yticklabels([nice[m] for m in order],fontsize=7.6)
for i,m in enumerate(order):
    if m=="native_shap":
        axb.get_yticklabels()[i].set_color(C_NAT); axb.get_yticklabels()[i].set_fontweight("bold")
        axb.axhspan(i-0.45,i+0.45,color="#f3eefb",zorder=0)
axb.invert_yaxis(); axb.set_xlim(0.18,0.95); axb.set_ylim(6.6,-0.6)
axb.set_xlabel("faithfulness",fontsize=7.8,labelpad=2)
for s in ("top","right","left"): axb.spines[s].set_visible(False)
axb.tick_params(length=0,labelsize=6.9)
leg=[Line2D([0],[0],marker="o",color="none",markerfacecolor=C_CIRC,markersize=7.5,label="native operator (circular)"),
     Line2D([0],[0],marker="o",color="none",markerfacecolor=C_ROB,markersize=7.5,label="neutral operators (robust)")]
axb.legend(handles=leg,loc="lower center",bbox_to_anchor=(0.5,1.03),ncol=2,fontsize=7.0,frameon=False,handletextpad=0.4,columnspacing=1.6)
fig.text(0.60,0.955,"b",**SERIF,fontsize=13,va="top"); fig.text(0.825,0.955,"Native op spares only native-SHAP",fontsize=8.8,ha="center",va="top",fontweight="bold")
fig.savefig(_a.out or "Fig_circularity.png",dpi=400,bbox_inches="tight",facecolor="white"); print("saved", _a.out or "Fig_circularity.png")
