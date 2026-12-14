import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rq2, rq3, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"font.family":"serif",
    "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#666666",
    "xtick.color":"#444444","ytick.color":"#444444","hatch.linewidth":0.8})
MU="$\\mu$CS"
GRAY, ORANGE, BLUE, AQUA = "#8c8c8c", "#f47230", "#257de0", "#00b894"
models=[("llama3.2-1b","Llama-3.2-1B"),("qwen2.5-1.5b","Qwen2.5-1.5B"),("gemma2-2b","Gemma-2-2B")]
# ---------------- RQ6.2: MAE vs budget ----------------
m=pd.read_csv(f"{rq2}/rq2_metrics.csv"); h=pd.read_csv(f"{rq2}/rq2_head_to_head.csv").set_index("model")
fig,axes=plt.subplots(1,3,figsize=(7.0,2.5),sharey=True)
for ax,(k,lab) in zip(axes,models):
    d=m[m.model==k]
    series=[("Random","Random",GRAY,"--","o"),
            (h.loc[k,"A_best_method"],"best baseline (chosen after the fact)",ORANGE,"-","s"),
            (h.loc[k,"B_best_method"],"best LeCov criterion (chosen after the fact)",AQUA,"-","^"),
            ("AA-CV","ours: AA-CV",BLUE,"-","D")]
    for meth,name,col,ls,mk in series:
        s=d[d.method==meth].sort_values("budget")
        ax.plot(s.budget*100,s.mae,color=col,ls=ls,lw=1.6,marker=mk,ms=4.5,mec="white",mew=0.6,label=name)
    ax.set_title(lab); ax.set_xticks([5,10,15]); ax.set_xticklabels(["5%","10%","15%"])
    ax.set_xlim(3.5,16.5); ax.set_ylim(0,0.9); ax.grid(axis="y",color="#e5e5e5",lw=0.6)
    ax.set_xlabel("selection budget")
axes[0].set_ylabel("MAE (lower is better)")
hd,lb=axes[0].get_legend_handles_labels()
fig.legend(hd,lb,loc="upper center",ncol=4,frameon=False,fontsize=6.8,bbox_to_anchor=(0.5,1.06))
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig(f"{outdir}/rq2_llm_prioritization.pdf",bbox_inches="tight")
fig.savefig(f"{outdir}/rq2_llm_prioritization.png",dpi=200,bbox_inches="tight")
# ---------------- RQ6.3: TSR and seeds ----------------
t=pd.read_csv(f"{rq3}/rq3_tsr.csv")
lecov=["KMAC","KKAC","IHNC","KMEC"]
groups=[("Random","Random",GRAY,None),("LeCov","LeCov (mean of 4 criteria)",ORANGE,None),
        ("AA-Zone","ours: AA-Zone",BLUE,None),("AA-Risk","ours: AA-Risk",AQUA,None),
        ("AA-Risk+Sched","ours: AA-Risk+Sched",AQUA,"////")]
fig,axes=plt.subplots(1,2,figsize=(7.0,2.6))
W=0.15; x=np.arange(len(models))
for j,(key,name,col,hatch) in enumerate(groups):
    for p,(metric,ax) in enumerate([("tsr",axes[0]),("failed_seeds",axes[1])]):
        vals,lo,hi,pts=[],[],[],[]
        for k,_ in models:
            d=t[t.model==k]
            if key=="LeCov":
                per=d[d.guidance.isin(lecov)].groupby("guidance")[metric].mean()
                vals.append(per.mean()); lo.append(per.mean()-per.min()); hi.append(per.max()-per.mean()); pts.append([])
            else:
                s=d[d.guidance==key][metric]; vals.append(s.mean()); lo.append(0); hi.append(0); pts.append(list(s))
        xs=x+(j-2)*W
        ax.bar(xs,vals,W*0.92,color=col if hatch is None else "white",edgecolor=col,hatch=hatch,lw=1.0,label=name)
        if key=="LeCov":
            ax.errorbar(xs,vals,yerr=[lo,hi],fmt="none",ecolor="#444444",elinewidth=0.8,capsize=2)
        for xi,pp in zip(xs,pts):
            if pp: ax.plot([xi]*len(pp),pp,ls="none",marker="o",ms=2.2,color="#333333")
for ax,yl in zip(axes,["test success rate (%)","seeds with a defect (of 30)"]):
    ax.set_xticks(x); ax.set_xticklabels([l for _,l in models]); ax.set_ylabel(yl)
    ax.grid(axis="y",color="#e5e5e5",lw=0.6); ax.set_axisbelow(True)
hd,lb=axes[0].get_legend_handles_labels()
fig.legend(hd,lb,loc="upper center",ncol=5,frameon=False,fontsize=6.8,bbox_to_anchor=(0.5,1.04))
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(f"{outdir}/rq3_llm_cgt.pdf",bbox_inches="tight")
fig.savefig(f"{outdir}/rq3_llm_cgt.png",dpi=200,bbox_inches="tight")
