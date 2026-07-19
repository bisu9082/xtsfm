"""Fig 4 - domain 2D attribution joint plots (heatmap + lag/variate marginals, YlOrRd)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.linewidth":0.8,"savefig.dpi":400})
SERIF={"fontfamily":"DejaVu Serif","fontweight":"bold"}
INK="#1a202c"; MUTE="#718096"; TGTC="#9b1c17"; COVC="#e08a3c"; LINEC="#b5241a"
wbe=json.load(open("results_realdata_wbe.json")); flu=json.load(open("results_realdata_flu.json"))
DOM=[dict(key="a",title="Wastewater · SARS-CoV-2",sub="4 cities · 117 windows",
          map=np.array(wbe["attribution_map"]),vlab=["SARS-CoV-2","Dextrorphan","Pheniramine","Codeine","Acetaminophen"]),
     dict(key="b",title="Climate–Influenza · H1N1",sub="200 windows",
          map=np.array(flu["attribution_map_varxblock"]),vlab=["H1N1 (log)","ONI","AO","MEI"])]
NB=6; lag_labels=["b0","b1","b2","b3","b4","b5"]
fig=plt.figure(figsize=(7.9,4.1))
LAYOUT={"a":dict(hx=0.085,w=0.285),"b":dict(hx=0.585,w=0.285)}
HY=0.15; HH=0.45; TOPY=0.66; TOPH=0.115; RW=0.05
for D in DOM:
    L=LAYOUT[D["key"]]; hx=L["hx"]; w=L["w"]; M=D["map"]; nvar=M.shape[0]; Mn=M/M.max()
    ax=fig.add_axes([hx,HY,w,HH]); axt=fig.add_axes([hx,TOPY,w,TOPH]); axr=fig.add_axes([hx+w+0.004,HY,RW,HH])
    im=ax.imshow(Mn,cmap="YlOrRd",aspect="auto",vmin=0,vmax=1)
    ax.set_xticks(range(NB)); ax.set_xticklabels(lag_labels,fontsize=6.8)
    ax.set_yticks(range(nvar)); ax.set_yticklabels(D["vlab"],fontsize=7.0)
    ax.get_yticklabels()[0].set_color(TGTC); ax.get_yticklabels()[0].set_fontweight("bold")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.set_xlabel("lag block   (b0 oldest → b5 recent)",fontsize=7.0,labelpad=2)
    for i in range(nvar):
        for j in range(NB):
            v=Mn[i,j]; tc="white" if v>0.62 else "#3a2410"
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=5.8,color=tc)
    lagprof=M.sum(0)
    axt.fill_between(range(NB),lagprof,color=LINEC,alpha=0.16,zorder=1)
    axt.plot(range(NB),lagprof,"-o",color=LINEC,lw=1.6,ms=3.5,zorder=2)
    axt.set_xlim(-0.5,NB-0.5); axt.set_xticks([]); ymax=lagprof.max()*1.15; axt.set_ylim(0,ymax)
    axt.set_yticks([0,round(lagprof.max(),2)]); axt.tick_params(axis="y",labelsize=5.6,length=2,pad=1)
    axt.set_ylabel(r"$\Sigma|\varphi|$",fontsize=7.2,labelpad=1)
    for s in ("top","right","bottom"): axt.spines[s].set_visible(False)
    varprof=M.sum(1); cols=[TGTC]+[COVC]*(nvar-1)
    axr.barh(range(nvar),varprof,color=cols,height=0.62,zorder=2); axr.axvline(0,color="#a0aec0",lw=0.9,zorder=3)
    axr.set_xlim(0,varprof.max()*1.05); axr.set_ylim(nvar-0.5,-0.5); axr.set_xticks([]); axr.set_yticks([])
    for sp in axr.spines.values(): sp.set_visible(False)
    axr.text(varprof.max()*0.5,-0.92,r"$\Sigma_{\mathrm{lag}}|\varphi|$",fontsize=6.2,color=MUTE,ha="center",va="bottom")
    cov=M[1:].sum()/M.sum()*100
    axr.text(varprof.max()*0.62,(nvar+0.5)/2,f"cov\n{cov:.0f}%",fontsize=6.6,color=COVC,ha="center",va="center",fontweight="bold",linespacing=0.95)
    cx=hx+w/2
    fig.text(hx-0.062,0.955,D["key"],**SERIF,fontsize=13,va="top")
    fig.text(cx,0.965,D["title"],fontsize=8.6,ha="center",va="top",fontweight="bold")
    fig.text(cx,0.925,D["sub"],fontsize=6.8,ha="center",va="top",color=MUTE)
cax=fig.add_axes([0.935,0.15,0.012,0.45]); cb=fig.colorbar(im,cax=cax); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6,length=2); cb.set_ticks([0,1]); cb.set_ticklabels(["low","high"])
fig.text(0.941,0.615,"relative\n|Shapley|",fontsize=6.0,ha="center",va="bottom",color=INK,linespacing=0.9)
fig.savefig("Fig_attribution.png",dpi=400,bbox_inches="tight",facecolor="white"); print("saved Fig_attribution.png")
