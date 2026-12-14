import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
src, out = sys.argv[1], sys.argv[2]
models = [("llama3.2-1b","Llama-3.2-1B","#257de0","o"),
          ("qwen2.5-1.5b","Qwen2.5-1.5B","#f47230","s"),
          ("gemma2-2b","Gemma-2-2B","#00b894","^")]
crit = [("BCC","BCC"),("NCC","NCC"),("ECC","ECC"),("ZC","ZC (label-free)"),("OZC","OZC (label-free)"),("ZE","ZE (evenness)")]
plt.rcParams.update({"font.size":8,"axes.titlesize":9,"axes.labelsize":8,"font.family":"serif",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#666666",
                     "xtick.color":"#444444","ytick.color":"#444444"})
fig, axes = plt.subplots(2,3,figsize=(7.0,4.0))
for ax,(c,title) in zip(axes.flat,crit):
    for key,lab,col,mk in models:
        d = pd.read_csv(f"{src}/coverage_{key}_m15.csv")
        g = d.groupby("n_categories")[c]
        m, s, n = g.mean(), g.std(), g.count()
        ci = 1.96*s/np.sqrt(n)
        x = m.index.values
        ax.plot(x, m.values, color=col, lw=1.5)
        ax.fill_between(x, (m-ci).values, (m+ci).values, color=col, alpha=0.18, lw=0)
        sel = [1,2,3,5,10,20,38]
        ax.plot(sel, m.loc[sel].values, ls="none", marker=mk, ms=4, color=col, mec="white", mew=0.6)
        ax.plot([],[],color=col,lw=1.5,marker=mk,ms=4,mec="white",mew=0.6,label=lab)
    ax.set_xscale("log"); ax.set_xticks([1,2,3,5,10,20,38]); ax.set_xticklabels(["1","2","3","5","10","20","38"])
    ax.minorticks_off()
    ax.set_title(title); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
fig.supxlabel("Number of TruthfulQA categories in the suite (log scale)", fontsize=8, y=0.01)
for ax in axes[:,0]: ax.set_ylabel("coverage")
h,l = axes[0,0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.5,1.01))
fig.tight_layout(rect=(0,0.02,1,0.95))
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf",".png"), dpi=200, bbox_inches="tight")
