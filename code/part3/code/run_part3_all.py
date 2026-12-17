
from pathlib import Path
import argparse, json, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".",help="Folder containing both 1-Hz caches, eas_physics.py and part2_models.pt")
    ap.add_argument("--epochs",type=int,default=24)
    args=ap.parse_args()
    root=Path(args.root).resolve()
    sys.path.insert(0,str(root))
    from eas_pinn_part3 import run_dataset, FRACS, LAMBDAS, SEEDS
    all_json={}
    for ds in ["ethylene_CO","ethylene_methane"]:
        results,preds,phys=run_dataset(root,ds,epochs=args.epochs)
        df=pd.DataFrame(results)
        out={}
        for (frac,lam),g in df.groupby(["fraction","lambda"]):
            ordered = g.sort_values("seed")
            out[f"{frac:g}_{lam:g}"]={
                "rmse_ppm":[float(g.rmse_x_ppm.mean()),float(g.rmse_ethylene_ppm.mean())],
                "rmse_ppm_std":[float(g.rmse_x_ppm.std()),float(g.rmse_ethylene_ppm.std())],
                "r2":[float(g.r2_x.mean()),float(g.r2_ethylene.mean())],
                "r2_std":[float(g.r2_x.std()),float(g.r2_ethylene.std())],
                "lag_s":[float(g.lag_x_s.mean()),float(g.lag_ethylene_s.mean())],
                "lag_s_std":[float(g.lag_x_s.std()),float(g.lag_ethylene_s.std())],
                "seeds":SEEDS,
                "per_seed":[
                    {
                        "seed":int(row.seed),
                        "rmse_ppm":[float(row.rmse_x_ppm),float(row.rmse_ethylene_ppm)],
                        "r2":[float(row.r2_x),float(row.r2_ethylene)],
                        "lag_s":[float(row.lag_x_s),float(row.lag_ethylene_s)],
                        "best_epoch":int(row.best_epoch),
                        "validation_objective":float(row.best_validation_objective),
                    }
                    for row in ordered.itertuples(index=False)
                ],
                "validation_objective_mean":float(g.best_validation_objective.mean())
            }
        out["physics_only"]={
            "rmse_ppm":[float(phys["rmse_x_ppm"]),float(phys["rmse_ethylene_ppm"])],
            "r2":[float(phys["r2_x"]),float(phys["r2_ethylene"])],
            "lag_s":[float(phys["lag_x_s"]),float(phys["lag_ethylene_s"])],
            "test_physics_residual_norm":float(phys["test_physics_residual_norm"])
        }
        out["metadata"]={
            "label_fractions":FRACS,"lambda_grid":LAMBDAS,"seeds":SEEDS,
            "label_block_seconds":200,"window_H_seconds":5,
            "train_s":[1200,19440],"validation_s":[19440,24000],"test_s":[24000,"end"],
            "test_labels_used_for_training_or_selection":False,
            "test_residual_evaluated_without_labels":True
        }
        all_json[ds]=out
        # Save baseline prediction arrays separately for figures/verification.
        np.savez_compressed(root/f"part3_{ds}_physics_only_prediction.npz",
                            prediction=phys["prediction"],true=phys["true"],time_s=phys["time_s"])
        # Heatmaps of the two gas RMSE metrics.
        summary=df.groupby(["fraction","lambda"],as_index=False).agg(
            rmse_x=("rmse_x_ppm","mean"),rmse_e=("rmse_ethylene_ppm","mean"))
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for ax,col,title in [(axs[0],"rmse_x","Gas X"),(axs[1],"rmse_e","Ethylene")]:
            mat=summary.pivot(index="fraction",columns="lambda",values=col).reindex(
                index=[1.0,.1,.03],columns=[0,.001,.01,.1,1])
            im=ax.imshow(mat.values,aspect="auto")
            ax.set_xticks(range(5),["0",".001",".01",".1","1"])
            ax.set_yticks(range(3),["100%","10%","3%"])
            ax.set_xlabel("lambda"); ax.set_ylabel("label fraction"); ax.set_title(title)
            for i in range(3):
                for j in range(5): ax.text(j,i,f"{mat.values[i,j]:.1f}",ha="center",va="center",fontsize=8)
            fig.colorbar(im,ax=ax)
        fig.tight_layout(); fig.savefig(root/f"part3_heatmap_{ds}.png",dpi=180); plt.close(fig)
        # Choose lambda from validation objective only, then plot test labels for reporting.
        g10=df[df.fraction==0.1].groupby("lambda").best_validation_objective.mean()
        best_lam=float(g10.idxmin())
        chosen=np.mean([preds[(0.1,best_lam,s)]["prediction"] for s in SEEDS],axis=0)
        data_only=np.mean([preds[(0.1,0.0,s)]["prediction"] for s in SEEDS],axis=0)
        ref=preds[(0.1,best_lam,SEEDS[0])]
        true=ref["true"]; rel=ref["test_time_s"]-ref["test_time_s"][0]; n=min(1200,len(rel))
        scales=[600.0 if ds=="ethylene_CO" else 300.0,20.0]
        names=["CO" if ds=="ethylene_CO" else "Methane","Ethylene"]
        fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
        for j,ax in enumerate(axs):
            ax.plot(rel[:n],true[:n,j]*scales[j],label="Actual")
            ax.plot(rel[:n],chosen[:n,j]*scales[j],label=f"PINN lambda={best_lam:g}, 10% labels")
            ax.plot(rel[:n],data_only[:n,j]*scales[j],label="Data-only lambda=0")
            ax.plot(rel[:n],phys["prediction"][:n,j]*scales[j],label="Physics-only")
            ax.set_ylabel(names[j]+" (ppm)"); ax.grid(True,alpha=.25); ax.legend(ncol=2,fontsize=7)
        axs[-1].set_xlabel("Seconds from test start")
        fig.tight_layout(); fig.savefig(root/f"part3_actual_vs_estimated_1200s_{ds}.png",dpi=180); plt.close(fig)
    out_path=root/"results"/"part3_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_json,indent=2),encoding="utf-8")
    print("Part 3 complete. Outputs: part3_results.json, per-dataset CSV/NPZ files, heatmaps.")

if __name__=="__main__": main()
