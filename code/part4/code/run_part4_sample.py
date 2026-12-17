from pathlib import Path
import argparse, json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import eas_pinn_part4 as p4

def save_one(sample_id, data_dir, out_dir, steps=1000, tau_min=0.2, lambda_multiplier=50.0, seed=2026):
    data_dir=Path(data_dir); out_dir=Path(out_dir)
    for d in ["results","tables","figures"]: (out_dir/d).mkdir(parents=True,exist_ok=True)
    meta,X=p4.load_uci308_sample(data_dir,sample_id)
    yn,scales,prep=p4.preprocess_sample(X)
    print(f"TRAIN sample={sample_id} label={meta['lab']} fb_peak={prep['fb_peak_hz']:.5f} Hz",flush=True)
    trained=p4.train_sample(yn,prep["fb_peak_hz"],tau_min=tau_min,seed=seed,
                            max_steps=steps,lambda_multiplier=lambda_multiplier)
    freq=p4.validate_frequency(yn,trained["yhat_norm"],trained["u"],trained["K"],trained["tau"],p4.FB_REFERENCE)
    label=str(meta["lab"])
    result={
        "sample":int(sample_id),"experiment":int(meta["exp"]),"label":label,"batch":str(meta["batch"]),"gas":str(meta["gas"]),
        "acetone_concentration_vol_percent":float(meta["ace_conc"]),
        "ethanol_concentration_vol_percent":float(meta["eth_conc"]),
        "tau":trained["tau"].tolist(),"K":trained["K"].tolist(),"fb":p4.FB_REFERENCE,
        "fb_measured_peak_hz":prep["fb_peak_hz"],
        "ratio_measured":freq["ratio_measured"],"ratio_model":freq["ratio_model"],
        "ratio_theory":freq["ratio_theory"],
        "ratio_measured_rmse":freq["ratio_measured_rmse"],"ratio_model_rmse":freq["ratio_model_rmse"],
        "frequency_latent_amplitude":freq["latent_amplitude"],
        "tau_min_s":tau_min,"K1_fixed_to_one":True,"u_nonnegative":True,
        "normalization_scales_raw":scales.tolist(),
        "mean_rmse_norm":trained["mean_rmse_norm"],"mean_r2":trained["mean_r2"],
        "lambda_physics":trained["lambda_physics"],"lambda_multiplier":lambda_multiplier,
        "best_step":trained["best_step"],"steps_run":trained["steps_run"],
        "best_validation_objective":trained["best_validation_objective"],
        "initial_loss_data":trained["initial_loss_data"],"initial_loss_physics":trained["initial_loss_physics"],
        "per_sensor_metrics":trained["metrics"],"preprocessing":prep,
        "seed":seed,"model":"FourierNet; tanh MLP; 16 yhat outputs + softplus latent u"
    }
    (out_dir/"results"/f"part4_sample_{sample_id}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez_compressed(out_dir/"results"/f"part4_sample_{sample_id}_curves.npz",
                        time_s=np.arange(yn.shape[1])/p4.FS,y_measured_norm=yn,
                        y_predicted_norm=trained["yhat_norm"],u=trained["u"])
    pd.DataFrame(trained["history"]).to_csv(out_dir/"tables"/f"part4_sample_{sample_id}_history.csv",index=False)
    pd.DataFrame({"sensor":np.arange(1,17),"tau_s":trained["tau"],"K":trained["K"],
                  "ratio_measured":freq["ratio_measured"],"ratio_model":freq["ratio_model"],
                  "ratio_theory":freq["ratio_theory"]}).to_csv(
                  out_dir/"tables"/f"part4_sample_{sample_id}_sensor_parameters.csv",index=False)
    # Fit plot: 4 panels of 4 sensors plus shared latent input.
    tt=np.arange(yn.shape[1])/p4.FS
    fig,axs=plt.subplots(5,1,figsize=(11,10),sharex=True)
    for j in range(4):
        ax=axs[j]
        for i in range(j*4,(j+1)*4):
            ax.plot(tt,yn[i],lw=.65,label=f"S{i+1} data")
            ax.plot(tt,trained["yhat_norm"][:,i],lw=.65,ls="--",label=f"S{i+1} PINN")
        ax.grid(alpha=.2); ax.set_ylabel(f"S{j*4+1}–S{j*4+4}")
        if j==0: ax.legend(ncol=4,fontsize=6)
    axs[-1].plot(tt,trained["u"],lw=1.0)
    axs[-1].set_ylabel("u(t)"); axs[-1].set_xlabel("Time (s)"); axs[-1].grid(alpha=.2)
    fig.suptitle(f"UCI 308 sample {sample_id} ({label}): 16 sensor fits and shared latent input")
    fig.tight_layout(); fig.savefig(out_dir/"figures"/f"part4_fit_u_{sample_id}.png",dpi=180); plt.close(fig)
    # Frequency validation.
    idx=np.arange(1,17)
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(idx,freq["ratio_measured"],"o-",label="Measured DFT ratio")
    ax.plot(idx,freq["ratio_model"],"d-.",label="PINN output ratio")
    ax.plot(idx,freq["ratio_theory"],"s--",label="First-order theory")
    ax.set_xlabel("Sensor"); ax.set_ylabel("Amplitude ratio at 0.075 Hz")
    ax.set_xticks(idx); ax.grid(alpha=.25); ax.legend()
    ax.set_title(f"Frequency validation: {label}")
    fig.tight_layout(); fig.savefig(out_dir/"figures"/f"part4_frequency_validation_{sample_id}.png",dpi=180); plt.close(fig)
    print(f"DONE sample={sample_id}; tau median={np.median(trained['tau']):.3f}s; RMSE={trained['mean_rmse_norm']:.4f}; R2={trained['mean_r2']:.4f}")
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="../datasets/uci308")
    ap.add_argument("--out-dir",default="..")
    ap.add_argument("--sample",type=int,required=True)
    ap.add_argument("--steps",type=int,default=1000)
    ap.add_argument("--tau-min",type=float,default=0.2)
    ap.add_argument("--lambda-multiplier",type=float,default=50.0)
    ap.add_argument("--seed",type=int,default=2026)
    a=ap.parse_args()
    save_one(a.sample,a.data_dir,a.out_dir,a.steps,a.tau_min,a.lambda_multiplier,a.seed)
