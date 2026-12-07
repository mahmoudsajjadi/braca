"""Plots for the preregistered task-shift and held-out precision studies."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS=Path(__file__).resolve().parents[1]/"results/upgrade"


def plot(figures):
    outputs=[]
    task=RESULTS/"task_shift/runs.csv"
    if task.is_file():
        table=pd.read_csv(task)
        table=table[table.status.eq("ok")]
        methods={"base_only":("Head only","#666666","o"), "braca":("Pilot rule","#174c75","D"),
                 "validation":("Validation split","#a84d17","s"), "dense_lora":("Dense 4-bit + LoRA","#087563","^")}
        fig,axes=plt.subplots(1,2,figsize=(6.42,2.2),sharey=True,layout="constrained")
        for panel,(size,data) in zip(axes,table.groupby("size"),strict=True):
            for method,(label,color,mark) in methods.items():
                values=data[data.method.eq(method)].groupby("cap").test_acc.agg(["mean","min","max"])
                y=100*values["mean"]
                panel.errorbar(100*values.index,y,yerr=[y-100*values["min"],100*values["max"]-y],
                               label=label,color=color,marker=mark,capsize=2,lw=1,ms=3)
            panel.set(title=f"{size:,} documents",xlabel="Eligible storage cap (%)",xticks=[5,10,20])
            panel.grid(axis="y",alpha=.22)
            panel.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("Test accuracy (%)")
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=7)
        name="fig_task_shift"
        fig.savefig(figures/f"{name}.pdf")
        fig.savefig(figures/f"{name}.png",dpi=160)
        plt.close(fig)
        outputs.append(name)
    held=RESULTS/"heldout/runs.csv"
    if held.is_file():
        raw=pd.read_csv(held)
        data=raw.assign(model=raw.measured_win.eq(raw.predicted_win),bit=raw.measured_win.eq(raw.bit_win))
        families={"vit_b":"ViT-B/16","distilbert":"DistilBERT","decoder":"Decoder"}
        fig,axes=plt.subplots(1,2,figsize=(6.42,2.1),layout="constrained")
        for ax,bits,metrics in [(axes[0],3,("model","bit")),(axes[1],4,("scale_cert","observed_cert"))]:
            vals=100*data[data.bits.eq(bits)].groupby("family")[list(metrics)].mean().reindex(families)
            x=np.arange(len(vals))
            keys=("High resolution","Bit-only rule") if bits==3 else ("Pre-rounding","Post-rounding")
            for j,metric in enumerate(metrics):
                ax.bar(x+(j-.5)*.31,vals[metric],width=.31,label=keys[j],color=("#174c75","#a84d17")[j])
            ax.set(xticks=x,xticklabels=list(families.values()),ylim=(0,105))
            ax.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
            ax.grid(axis="y",alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set(ylabel="Correct signs (%)",title="(a) Three bits")
        axes[1].set(ylabel="Certified cases (%)",title="(b) Four bits")
        name="fig_heldout_families"
        fig.savefig(figures/f"{name}.pdf")
        fig.savefig(figures/f"{name}.png",dpi=160)
        plt.close(fig)
        outputs.append(name)
    name=_regimes(figures)
    if name:
        outputs.append(name)
    return outputs


def _paired(a,b):
    from scipy import stats
    d=(100*(a-b)).dropna()
    if len(d)<2:
        return None
    half=float(stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return float(d.mean()),half


def _regimes(figures):
    """Layerwise BRaCA minus the uniform split at equal adapter bytes, by cap and adaptation size."""
    panels=[]
    for path,title in ((RESULTS/"task_shift_regimes/distilbert/runs.csv","(a) DistilBERT, AG News"),
                       (RESULTS/"stage2/a28_sst2/runs.csv","(b) DistilBERT, SST-2"),
                       (RESULTS/"task_shift_regimes/decoder/runs.csv","(c) Qwen2.5-0.5B, AG News")):
        if not path.is_file():
            return None
        data=pd.read_csv(path)
        data=data[data.status.eq("ok")]
        if "sst2" in str(path):
            extra=RESULTS/"stage2/a28_sst2_boundary/runs.csv"
            if extra.is_file():
                more=pd.read_csv(extra)
                data=pd.concat([data,more[more.status.eq("ok")]])
        panels.append((title,data.pivot_table(index=["size","cap","seed"],columns="method",values="test_acc")))
    sizes={200:("#257de0","o"),500:("#f47230","s"),2000:("#00b894","^")}
    fig,axes=plt.subplots(1,3,figsize=(6.42,2.3),layout="constrained")
    for ax,(title,wide) in zip(axes,panels,strict=True):
        for offset,(size,(color,mark)) in zip((-.25,0,.25),sizes.items()):
            if size not in wide.index.get_level_values("size"):
                continue
            rows=[]
            for cap,group in wide.xs(size,level="size").groupby(level="cap"):
                result=_paired(group["braca_share"],group["validation"])
                if result:
                    rows.append((100*cap+offset,*result))
            if rows:
                x,y,h=zip(*rows)
                ax.errorbar(x,y,yerr=h,color=color,marker=mark,ms=3.5,lw=1,capsize=2,label=f"$N$ = {size:,}")
        ax.axhline(0,color="#9c9c9c",lw=.8)
        ax.set(title=title,xlabel="Eligible storage cap (%)",xticks=[5,8,10,12.5],xticklabels=["5","8","10","12.5"])
        ax.title.set_fontsize(8)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Difference (points)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False,fontsize=7)
    name="fig_task_regimes"
    fig.savefig(figures/f"{name}.pdf")
    fig.savefig(figures/f"{name}.png",dpi=160)
    plt.close(fig)
    return name
