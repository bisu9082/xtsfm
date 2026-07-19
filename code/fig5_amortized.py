"""Fig 5 - (a) amortized cost-faithfulness, (b) cross-model agreement scatter."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
SERIF={"fontfamily":"DejaVu Serif","fontweight":"bold"}
INK="#1f2933"; MUTE="#7b8794"
C_SHAP="#7048d1"; C_AMORT="#dc2626"; C_EXACT="#4c2a92"; C_BLUE="#2563eb"
am=json.load(open("results_amortized.json")); rob=json.load(open("results_robustness.json")); cm=json.load(open("results_crossmodel.json"))
n=30; m_perm=48; cost_exact=m_perm*(n+1); cost_amort=1
faith_exact=am["faith_full"]; faith_amort=am["faith_amortized"]
random_floor=float(np.mean(rob["native"]["random"]))
fig=plt.figure(figsize=(7.6,3.6))
# (a)
axa=fig.add_axes([0.085,0.17,0.40,0.64])
axa.axhline(faith_exact,ls=(0,(4,2)),color=C_EXACT,lw=0.9,alpha=0.6,zorder=1)
axa.axhline(random_floor,ls=(0,(2,2)),color=MUTE,lw=0.9,alpha=0.7,zorder=1)
axa.text(2200,random_floor+0.006,"random floor",fontsize=6.2,color=MUTE,ha="right",va="bottom")
axa.annotate("",xy=(cost_amort*1.4,faith_amort),xytext=(cost_exact*0.7,faith_exact),
             arrowprops=dict(arrowstyle="->",color="#111111",lw=1.2,connectionstyle="arc3,rad=0.15"),zorder=2)
axa.plot(cost_exact,faith_exact,"o",color=C_EXACT,ms=11,zorder=4,markeredgecolor="white",markeredgewidth=1)
axa.plot(cost_amort,faith_amort,"o",color=C_AMORT,ms=11,zorder=4,markeredgecolor="white",markeredgewidth=1)
axa.text(cost_exact,faith_exact+0.022,"exact\npermutation-SHAP",fontsize=6.8,color=C_EXACT,ha="center",va="bottom",fontweight="bold",linespacing=0.95)
axa.text(0.55,faith_amort-0.02,"amortized\n(1 forward)",fontsize=6.8,color=C_AMORT,ha="left",va="top",fontweight="bold",linespacing=0.95)
axa.text(40,0.66,f"{faith_amort/faith_exact*100:.0f}% faithfulness\n~{cost_exact//100*100:,}× fewer\nforward passes",fontsize=7.0,color=INK,ha="center",va="center",linespacing=1.1)
axa.set_xscale("log"); axa.set_xlim(0.5,3000); axa.set_ylim(0.35,0.87)
axa.set_xlabel("forward passes per explanation  (log)",fontsize=7.6); axa.set_ylabel("faithfulness",fontsize=7.6)
axa.spines["top"].set_visible(False); axa.spines["right"].set_visible(False)
axa.tick_params(labelsize=6.8,length=2); axa.grid(axis="y",color="#edf2f7",lw=0.7,zorder=0)
fig.text(0.03,0.95,"a",**SERIF,fontsize=13,va="top"); fig.text(0.29,0.95,"Amortized estimator: cost vs faithfulness",fontsize=8.4,ha="center",va="top",fontweight="bold")
# (b) cross-model scatter
axb=fig.add_axes([0.635,0.17,0.30,0.64])
Mo=np.array(cm["phi_moirai"]).flatten(); Ch=np.array(cm["phi_chronos"]).flatten(); r=float(cm["mean_r"]); ncell=Mo.size
lim=[min(Mo.min(),Ch.min())-0.06, max(Mo.max(),Ch.max())+0.06]
axb.plot(lim,lim,ls=(0,(4,3)),color="#b7c0cc",lw=1.0,zorder=1)
axb.scatter(Mo,Ch,s=30,c=C_BLUE,alpha=0.72,edgecolors="white",linewidths=0.5,zorder=3)
axb.set_xlim(lim); axb.set_ylim(lim); axb.set_aspect("equal","box")
axb.set_xlabel(r"Moirai attribution $\varphi$",fontsize=7.6); axb.set_ylabel(r"Chronos attribution $\varphi$",fontsize=7.6)
axb.spines["top"].set_visible(False); axb.spines["right"].set_visible(False)
axb.tick_params(labelsize=6.8,length=2); axb.grid(color="#eef2f7",lw=0.7,zorder=0)
axb.text(0.05,0.95,f"Pearson $r={r:.2f}$",transform=axb.transAxes,fontsize=8.0,va="top",ha="left",fontweight="bold",color=C_BLUE)
axb.text(0.05,0.855,f"{ncell} cells, 8 seeds",transform=axb.transAxes,fontsize=6.4,va="top",ha="left",color=MUTE)
axb.text(0.97,0.06,"y = x",transform=axb.transAxes,fontsize=6.2,color=MUTE,ha="right",va="bottom")
fig.text(0.58,0.95,"b",**SERIF,fontsize=13,va="top"); fig.text(0.80,0.95,"Attributions agree across two TSFMs",fontsize=8.4,ha="center",va="top",fontweight="bold")
fig.savefig("Fig_practicality.png",dpi=400,bbox_inches="tight",facecolor="white"); print("saved Fig_practicality.png")
