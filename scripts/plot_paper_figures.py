"""Generate academic figures from completed P03 AutoGluon artifacts."""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
LABELS={"svm_rbf":"SVM-RBF","extra_trees":"Extra Trees","autogluon_tabular":"AutoGluon"}
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--run-id"); p.add_argument("--dpi",type=int,default=600)
 a=p.parse_args(); base=ROOT/"outputs"/"autogluon"
 fs=list(base.glob("*/vibration/metrics.json")) if base.exists() else []
 if a.run_id: fs=[x for x in fs if x.parents[1].name==a.run_id]
 if not fs: raise FileNotFoundError("No completed AutoGluon vibration metrics found.")
 mp=max(fs,key=lambda x:x.stat().st_mtime); d=json.loads(mp.read_text(encoding="utf-8")); run=mp.parents[1].name
 out=ROOT/"outputs"/"paper_figures"/run; out.mkdir(parents=True,exist_ok=True); made=[]
 plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
 def save(fig,n):
  fig.savefig(out/(n+".png"),dpi=a.dpi,bbox_inches="tight",facecolor="white"); fig.savefig(out/(n+".pdf"),bbox_inches="tight",facecolor="white"); plt.close(fig); made.append(n)
 # Figure 1: method flow
 fig,ax=plt.subplots(figsize=(12,3)); ax.set_xlim(0,12); ax.set_ylim(0,3); ax.axis("off")
 nodes=["Vibration\nacquisitions","Windowing +\nfeatures","Outer LOLO\nby load","Grouped inner\nvalidation","Held-out load\nprediction","Acquisition\nmajority vote"]; xs=np.linspace(.9,11.1,6)
 for i,(x,t) in enumerate(zip(xs,nodes)):
  ax.text(x,1.6,t,ha="center",va="center",bbox=dict(boxstyle="round,pad=.5",fc="#edf2f7",ec="#334155"))
  if i<5: ax.annotate("",(xs[i+1]-.7,1.6),(x+.7,1.6),arrowprops=dict(arrowstyle="->"))
 ax.text(6,.4,"Held-out load excluded from training and model selection",ha="center",color="#9f1239"); ax.set_title("Acquisition-grouped LOLO experimental workflow",weight="bold"); save(fig,"fig01_experimental_workflow")
 # Figure 2: model comparison on same outer folds
 c=d.get("comparison",{}); names=list(c)
 if names:
  x=np.arange(len(names)); w=.36; fig,ax=plt.subplots(figsize=(8,4.5))
  b1=ax.bar(x-w/2,[c[n]["macro_f1"] for n in names],w,label="Macro-F1"); b2=ax.bar(x+w/2,[c[n]["balanced_accuracy"] for n in names],w,label="Balanced accuracy")
  ax.bar_label(b1,fmt="%.3f",padding=2); ax.bar_label(b2,fmt="%.3f",padding=2); ax.set_xticks(x,[LABELS.get(n,n) for n in names]); ax.set_ylim(0,1.12); ax.set_ylabel("Score"); ax.legend(frameon=False,ncol=2); ax.grid(axis="y",alpha=.2); ax.set_title("Classifier comparison — identical outer LOLO folds"); save(fig,"fig02_model_comparison")
 # Figure 3: acquisition-level confusion matrices
 models=[("AutoGluon",d)]+[(LABELS.get(k,k),v) for k,v in d.get("baselines_same_outer_folds",{}).items()]; models=[z for z in models if z[1].get("confusion_matrix")]
 if models:
  fig,axs=plt.subplots(1,len(models),figsize=(4.5*len(models),4.5),squeeze=False)
  for ax,(name,v) in zip(axs[0],models):
   cm=np.asarray(v["confusion_matrix"]); labs=[str(z) for z in v["labels"]]; im=ax.imshow(cm,cmap="Blues"); ax.set_xticks(range(len(labs)),labs,rotation=45); ax.set_yticks(range(len(labs)),labs); ax.set_xlabel("Predicted severity (mm)"); ax.set_ylabel("True severity (mm)"); ax.set_title(name)
   for i in range(len(labs)):
    for j in range(len(labs)): ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8)
  fig.suptitle("Acquisition-level confusion matrices"); fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8); save(fig,"fig03_confusion_matrices")
 # Figure 4: per-class metrics
 pc=d.get("per_class",{}); labs=[str(z) for z in d.get("labels",[]) if str(z) in pc]
 if labs:
  fig,ax=plt.subplots(figsize=(8,4.5)); x=np.arange(len(labs)); w=.24
  for i,k in enumerate(["precision","recall","f1-score"]): ax.bar(x+(i-1)*w,[pc[z][k] for z in labs],w,label=k)
  ax.set_xticks(x,[z+" mm" for z in labs]); ax.set_ylim(0,1.08); ax.legend(frameon=False); ax.grid(axis="y",alpha=.2); ax.set_title("Per-class performance — AutoGluon"); save(fig,"fig04_per_class_metrics")
 # Figure 5: acquisition accuracy by held-out load
 pred=Path(d.get("acquisition_predictions_path",mp.parent/"acquisition_predictions.csv")); pred=pred if pred.is_absolute() else ROOT/pred
 if not pred.exists(): pred=mp.parent/"acquisition_predictions.csv"
 if pred.exists():
  q=pd.read_csv(pred,dtype={"y_true":str,"y_pred":str}); g="load_w" if "load_w" in q else ("group" if "group" in q else None)
  if g:
   s=q.assign(ok=q.y_true==q.y_pred).groupby(g).ok.agg(["mean","count"]).reset_index(); fig,ax=plt.subplots(figsize=(6,4)); bars=ax.bar(s[g].astype(str),s["mean"]); ax.bar_label(bars,labels=[f"{v:.3f} n={n}" for v,n in zip(s["mean"],s["count"])]); ax.set_ylim(0,1.12); ax.set_xlabel("Held-out load (W)"); ax.set_ylabel("Acquisition accuracy"); ax.set_title("Accuracy by held-out operating load"); ax.grid(axis="y",alpha=.2); save(fig,"fig05_accuracy_by_held_out_load")
 # Figure 6: descriptive feature correlation, not importance
 fp=ROOT/"data/processed/mehran_vibration_features.csv"
 if fp.exists():
  f=pd.read_csv(fp); cols=[z for z in f if z.startswith("vibration__") and pd.api.types.is_numeric_dtype(f[z])]
  if len(cols)>1:
   cols=f[cols].var().nlargest(18).index.tolist(); corr=f[cols].corr(); fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1); ticks=[z.replace("vibration__","").replace("_"," ") for z in cols]; ax.set_xticks(range(len(ticks)),ticks,rotation=75,ha="right",fontsize=7); ax.set_yticks(range(len(ticks)),ticks,fontsize=7); ax.set_title("Vibration feature correlation (descriptive, not importance)"); fig.colorbar(im,ax=ax); save(fig,"fig06_vibration_feature_correlation")
 manifest={"run_id":run,"metrics_source":str(mp),"figures":made,"formats":["PNG","PDF"],"dpi":a.dpi,"evaluation_unit":"acquisition_majority_vote","limitations":["No raw waveform or FFT plots are fabricated.","Feature correlation is not feature importance."]}
 (out/"figure_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
 (out/"README.md").write_text("# P03 publication figures\n\nRun: "+run+"\n\nPNG and PDF exports. All classification metrics use acquisition-level evaluation. Raw waveform/FFT figures require separately validated raw-signal extraction. Feature correlation is descriptive, not feature importance.\n",encoding="utf-8")
 print("Generated",len(made),"figures in",out); [print(" -",n) for n in made]
if __name__=="__main__": main()
