"""Regenerate README figures from the committed experimental artifacts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"docs/images";OUT.mkdir(exist_ok=True)
r=json.loads((ROOT/"artifacts/comparison.json").read_text())["results"]
t=json.loads((ROOT/"artifacts/training.json").read_text())
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#ccd6e3","text.color":"#1b304b","axes.labelcolor":"#1b304b","figure.facecolor":"white"})
names=["Fourier + hash","Fourier + Qdrant","Neural + hash","Neural + Qdrant"]
keys=["fourier_hash","fourier_vector","neural_hash","neural_vector"]
colors=["#8ca3cb","#315b9a","#8bbaa9","#087f78"]
def save(fig,name):
    fig.savefig(OUT/name,dpi=170,bbox_inches="tight",pad_inches=.3);plt.close(fig)
fig,ax=plt.subplots(figsize=(10.5,4.6))
fig.subplots_adjust(top=.79,bottom=.18)
fig.text(.06,.95,"Four-way design",fontsize=24,weight="bold")
fig.text(.06,.87,"Two independent feature extractors × two retrieval mechanisms",fontsize=12,color="#52647c")
ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis("off")
def block(x,y,w,h,title,sub,col):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.03,rounding_size=.1",fc="#f2f6fa",ec=col,lw=1.5))
    ax.text(x+w/2,y+h*.66,title,ha="center",va="center",weight="bold",color=col,fontsize=12)
    ax.text(x+w/2,y+h*.30,sub,ha="center",va="center",fontsize=10)
block(.1,3.25,4.5,1.05,"Fourier","STFT → sparse landmark pairs",colors[1])
block(5.4,3.25,4.5,1.05,"Neural","Raw waveform → learned embeddings",colors[3])
for i,(x,label,sub) in enumerate([(.1,"Exact hash","Integer tuples"),(2.5,"Vector DB","Euclidean KNN"),(5.4,"Exact hash","12-bit LSH key"),(7.8,"Vector DB","Euclidean KNN")]):
    block(x,1.7,2.1,.91,label,sub,colors[i])
    xx=2.35 if i<2 else 7.65
    ax.add_patch(FancyArrowPatch((xx,3.25),(x+1.05,2.63),arrowstyle="-|>",mutation_scale=14,color="#52647c"))
block(.1,.2,9.8,.85,"Temporal offset voting","Shared recognition and rejection logic · identical test queries","#52647c")
for x in [1.15,3.55,6.45,8.85]:
    ax.add_patch(FancyArrowPatch((x,1.7),(x,1.06),arrowstyle="-|>",mutation_scale=14,color="#52647c"))
save(fig,"architecture.png")
fig,ax=plt.subplots(figsize=(9.5,4.7))
loss=np.array(t["loss"]); ax.plot(np.arange(1,len(loss)+1),loss,c="#087f78",alpha=.65,lw=1.1,label="Mini-batch loss")
smooth=np.convolve(loss,np.ones(15)/15,mode="valid");ax.plot(np.arange(15,len(loss)+1),smooth,c="#173c60",lw=2,label="15-step moving average")
ax.set_title("Training from random initialization",loc="left",fontsize=20,weight="bold",pad=15)
ax.set_xlabel("Adam update");ax.set_ylabel("Symmetric contrastive loss");ax.grid(alpha=.2);ax.legend(frameon=False)
save(fig,"training_loss.png")
fig,axs=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
fig.suptitle("Controlled comparison on unseen synthetic tracks",fontsize=20,weight="bold",ha="left",x=.02)
correct=[r[k]["known_correct"] for k in keys]; rejected=[r[k]["negative_rejected"] for k in keys]
axs[0].barh(names,correct,color=colors);axs[0].invert_yaxis();axs[0].set_xlim(0,24);axs[0].set_xlabel("Correct / 20 known queries");axs[0].set_title("Track identification",loc="left",weight="bold")
for i,(a,b) in enumerate(zip(correct,rejected)):axs[0].text(a+.3,i,f"{a}/20",va="center",weight="bold")
times=[r[k]["median_search_ms"] for k in keys]
axs[1].scatter(times,names,c=colors,s=125,edgecolors="#28435b",linewidths=.4);axs[1].set_xscale("log");axs[1].invert_yaxis();axs[1].set_xlim(.07,4000);axs[1].set_xlabel("Median search time (ms, log scale)");axs[1].set_title("Local retrieval latency",loc="left",weight="bold")
for i,v in enumerate(times):axs[1].text(v*1.09,i,f"{v:.2f}",va="center",fontsize=10)
for ax in axs:ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
save(fig,"comparison.png")
