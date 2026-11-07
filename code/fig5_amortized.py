"""Fig 5 - (a) amortized cost-faithfulness over 5 seeded runs, (b) cross-model agreement.

Panel (a) is drawn entirely from results_amortized_percell.json, i.e. from one
protocol (m_perm=48, 60 train / 10 test windows, native-operator deletion).
The earlier version drew a 'random floor' taken from results_robustness.json,
which is a different protocol (m_perm=64, 12 seeds, neutral-operator mean); the
manuscript's own footnote states those two faithfulness scales are not
comparable, so the line has been removed rather than rescaled.
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
SERIF={"fontfamily":"DejaVu Serif","fontweight":"bold"}
INK="#1f2933"; MUTE="#7b8794"
C_AMORT="#dc2626"; C_EXACT="#4c2a92"; C_BLUE="#2563eb"

pc=json.load(open("results_amortized_percell.json"))
cm=json.load(open("results_crossmodel.json"))
n=30; m_perm=pc["config"]["m_perm"]; cost_exact=m_perm*(n+1); cost_amort=1
F=[r["summary"]["faithfulness"] for r in pc["runs"]]
amort=np.array([f["native_amortized"] for f in F])
exact=np.array([f["native_exact"] for f in F])
faith_exact=float(exact.mean())
ratio=pc["across_runs"]["native_ratio"]
assert np.ptp(exact) < 1e-9, "exact faithfulness differs across runs"

fig=plt.figure(figsize=(7.6,3.6))
axa=fig.add_axes([0.085,0.17,0.40,0.64])
axa.axhline(faith_exact,ls=(0,(4,2)),color=C_EXACT,lw=0.9,alpha=0.6,zorder=1)
axa.annotate("",xy=(2.3,0.893),xytext=(cost_exact*0.55,0.986),
             arrowprops=dict(arrowstyle="->",color="#111111",lw=1.2,connectionstyle="arc3,rad=0.22"),zorder=2)
# exact estimator: one deterministic value
axa.plot(cost_exact,faith_exact,"o",color=C_EXACT,ms=11,zorder=4,markeredgecolor="white",markeredgewidth=1)
# amortized: 5 seeded runs, mean + spread
axa.plot([cost_amort,cost_amort],[amort.min(),amort.max()],"-",color=C_AMORT,lw=1.6,alpha=0.45,
         solid_capstyle="round",zorder=3)
axa.plot([cost_amort]*len(amort),amort,"o",color=C_AMORT,ms=4.2,alpha=0.55,zorder=4,
         markeredgecolor="white",markeredgewidth=0.5)
axa.plot(cost_amort,amort.mean(),"o",color=C_AMORT,ms=11,zorder=5,markeredgecolor="white",markeredgewidth=1)
axa.text(cost_exact,faith_exact+0.018,"exact\npermutation-SHAP",fontsize=6.8,color=C_EXACT,
         ha="center",va="bottom",fontweight="bold",linespacing=0.95)
axa.text(1.35,0.783,"amortized\n(1 forward, 5 seeds)",fontsize=6.8,color=C_AMORT,
         ha="left",va="top",fontweight="bold",linespacing=0.95)
axa.text(170,0.805,
         f"{ratio['mean']*100:.1f}% of exact faithfulness\n"
         f"({ratio['min']*100:.1f}–{ratio['max']*100:.1f}% over 5 seeds)\n"
         f"~{cost_exact//100*100:,}× fewer forward passes",
         fontsize=7.0,color=INK,ha="center",va="center",linespacing=1.15)
axa.set_xscale("log"); axa.set_xlim(0.45,4000); axa.set_ylim(0.70,1.055)
axa.set_xlabel("forward passes per explanation  (log)",fontsize=7.6)
axa.set_ylabel("faithfulness  (native operator)",fontsize=7.6)
axa.spines["top"].set_visible(False); axa.spines["right"].set_visible(False)
axa.tick_params(labelsize=6.8,length=2); axa.grid(axis="y",color="#edf2f7",lw=0.7,zorder=0)
fig.text(0.03,0.95,"a",**SERIF,fontsize=13,va="top")
fig.text(0.29,0.95,"Amortized estimator: cost vs faithfulness",fontsize=8.4,ha="center",va="top",fontweight="bold")

axb=fig.add_axes([0.635,0.17,0.30,0.64])
Mo=np.array(cm["phi_moirai"]).flatten(); Ch=np.array(cm["phi_chronos"]).flatten()
r=float(cm["mean_r"]); ncell=Mo.size
lim=[min(Mo.min(),Ch.min())-0.06, max(Mo.max(),Ch.max())+0.06]
axb.plot(lim,lim,ls=(0,(4,3)),color="#b7c0cc",lw=1.0,zorder=1)
axb.scatter(Mo,Ch,s=30,c=C_BLUE,alpha=0.72,edgecolors="white",linewidths=0.5,zorder=3)
axb.set_xlim(lim); axb.set_ylim(lim); axb.set_aspect("equal","box")
axb.set_xlabel(r"Moirai attribution $\varphi$",fontsize=7.6)
axb.set_ylabel(r"Chronos attribution $\varphi$",fontsize=7.6)
axb.spines["top"].set_visible(False); axb.spines["right"].set_visible(False)
axb.tick_params(labelsize=6.8,length=2); axb.grid(color="#eef2f7",lw=0.7,zorder=0)
axb.text(0.05,0.95,f"Pearson $r={r:.2f}$",transform=axb.transAxes,fontsize=8.0,va="top",ha="left",fontweight="bold",color=C_BLUE)
axb.text(0.05,0.855,f"{ncell} cells, 8 seeds",transform=axb.transAxes,fontsize=6.4,va="top",ha="left",color=MUTE)
axb.text(0.97,0.06,"y = x",transform=axb.transAxes,fontsize=6.2,color=MUTE,ha="right",va="bottom")
fig.text(0.58,0.95,"b",**SERIF,fontsize=13,va="top")
fig.text(0.80,0.95,"Attributions agree across two TSFMs",fontsize=8.4,ha="center",va="top",fontweight="bold")
fig.savefig("Fig_practicality.png",dpi=400,bbox_inches="tight",facecolor="white")
print("saved Fig_practicality.png")
print(f"exact {faith_exact:.4f} (identical across runs)")
print(f"amortized mean {amort.mean():.4f}  min {amort.min():.4f}  max {amort.max():.4f}")
print(f"ratio {ratio['mean']*100:.1f}%  [{ratio['min']*100:.1f}, {ratio['max']*100:.1f}]  cost {cost_exact} -> 1")
