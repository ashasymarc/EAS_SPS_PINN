"""
Part 4 (P3): continuous-time PINN for UCI 308.
The model maps normalized time to [16 sensor responses, shared latent u(t)].
Physics residuals are differentiated with torch.autograd.grad at freshly sampled collocation points.
"""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import resample_poly, sosfiltfilt

FS_RAW=25.0
FS=5.0
DECIMATION=5
N_SENSORS=16
N_POINTS=7500
EXPOSURE_WINDOW=(40.0,170.0)
FB_REFERENCE=0.075
AA_CUTOFF_HZ=2.0
AA_TAPS=201
HP_CUTOFF_HZ=0.07
TAU_MIN_DEFAULT=0.2
SEED=2026

def set_seed(seed:int=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def fir_lowpass_hamming(fc_hz:float,fs_hz:float,numtaps:int)->np.ndarray:
    if numtaps<3 or numtaps%2==0: raise ValueError("numtaps must be odd and >=3")
    if not 0<fc_hz<fs_hz/2: raise ValueError("cutoff must lie below Nyquist")
    n=np.arange(numtaps,dtype=np.float64)-(numtaps-1)/2
    h=(2*fc_hz/fs_hz)*np.sinc((2*fc_hz/fs_hz)*n)
    h*=np.hamming(numtaps)
    return h/np.sum(h)

def fir_filter_centered(x:np.ndarray,h:np.ndarray)->np.ndarray:
    x=np.asarray(x,dtype=np.float64)
    m=(len(h)-1)//2
    xp=np.pad(x,(m,m),mode="reflect")
    return np.convolve(xp,h,mode="valid")

def anti_alias_decimate(x:np.ndarray)->tuple[np.ndarray,np.ndarray]:
    h=fir_lowpass_hamming(AA_CUTOFF_HZ,FS_RAW,AA_TAPS)
    filtered=fir_filter_centered(x,h)
    return filtered[::DECIMATION],h

def butterworth3_sos(fc_hz:float,fs_hz:float,kind:str)->np.ndarray:
    t=math.tan(math.pi*fc_hz/fs_hz)
    den1=1+t; den2=1+t+t*t
    a1=(t-1)/(t+1)
    a2=np.array([1.0,(-2+2*t*t)/den2,(1-t+t*t)/den2],dtype=np.float64)
    if kind=="highpass":
        b1=np.array([1/den1,-1/den1,0.0])
        b2=np.array([1/den2,-2/den2,1/den2])
    elif kind=="lowpass":
        b1=np.array([t/den1,t/den1,0.0])
        b2=np.array([t*t/den2,2*t*t/den2,t*t/den2])
    else: raise ValueError("kind must be highpass or lowpass")
    return np.vstack([
        [b1[0],b1[1],b1[2],1.0,a1,0.0],
        [b2[0],b2[1],b2[2],a2[0],a2[1],a2[2]]
    ]).astype(np.float64)

def sosfilt_custom(sos:np.ndarray,x:np.ndarray)->np.ndarray:
    y=np.asarray(x,dtype=np.float64).copy()
    for sec in np.asarray(sos,dtype=np.float64):
        b0,b1,b2,a0,a1,a2=sec
        b0,b1,b2=b0/a0,b1/a0,b2/a0
        a1,a2=a1/a0,a2/a0
        x0=float(y[0]); den=1+a1+a2; num=b0+b1+b2
        yss=(num/den)*x0 if abs(den)>1e-30 else 0.0
        z1=yss-b0*x0; z2=b2*x0-a2*yss
        out=np.empty_like(y)
        for i,xn in enumerate(y):
            yn=b0*xn+z1
            z1=b1*xn-a1*yn+z2
            z2=b2*xn-a2*yn
            out[i]=yn
        y=out
    return y

def sosfiltfilt_custom(sos:np.ndarray,x:np.ndarray,padlen:int=24)->np.ndarray:
    x=np.asarray(x,dtype=np.float64)
    left=2*x[0]-x[padlen:0:-1]
    right=2*x[-1]-x[-2:-padlen-2:-1]
    ext=np.concatenate([left,x,right])
    y=sosfilt_custom(sos,ext)
    y=sosfilt_custom(sos,y[::-1])[::-1]
    return y[padlen:-padlen]

def highpass_signal(x:np.ndarray)->np.ndarray:
    return sosfiltfilt_custom(butterworth3_sos(HP_CUTOFF_HZ,FS,"highpass"),x)

def dft_bluestein(x:np.ndarray)->np.ndarray:
    x=np.asarray(x,dtype=np.complex128).reshape(-1); n=x.size
    m=1 << (2*n-2).bit_length()
    k=np.arange(n,dtype=np.float64)
    cneg=np.exp(-1j*np.pi*k*k/n); cpos=np.exp(1j*np.pi*k*k/n)
    a=np.zeros(m,dtype=np.complex128); b=np.zeros(m,dtype=np.complex128)
    a[:n]=x*cneg; b[:n]=cpos
    if n>1:
        j=np.arange(1,n,dtype=np.float64)
        b[m-n+1:]=np.exp(1j*np.pi*j[::-1]*j[::-1]/n)
    conv=np.fft.ifft(np.fft.fft(a)*np.fft.fft(b))
    return cneg*conv[:n]

def one_sided_amplitude(x:np.ndarray,fs:float)->tuple[np.ndarray,np.ndarray]:
    x=np.asarray(x,dtype=np.float64)
    t=np.arange(x.size,dtype=np.float64); tc=t-t.mean()
    xc=x-x.mean(); den=np.dot(tc,tc)
    x=xc-(np.dot(tc,xc)/den if den>0 else 0.0)*tc
    w=np.hanning(x.size)
    X=dft_bluestein(x*w)
    f=np.fft.rfftfreq(x.size,d=1/fs)
    mag=np.abs(X[:x.size//2+1])/max(w.sum(),1e-15)
    if mag.size>2: mag[1:-1]*=2
    return f,mag

def amplitude_at_frequency(x:np.ndarray,fs:float,f0:float)->float:
    x=np.asarray(x,dtype=np.float64)
    t=np.arange(x.size)/fs
    w=np.hanning(x.size)
    z=np.sum((x-np.mean(x))*w*np.exp(-2j*np.pi*f0*t))
    return float(2*np.abs(z)/max(w.sum(),1e-15))

def estimate_fb(y5:np.ndarray)->tuple[float,np.ndarray,np.ndarray]:
    lo=int(EXPOSURE_WINDOW[0]*FS); hi=int(EXPOSURE_WINDOW[1]*FS)
    spectra=[]; fref=None
    for i in range(N_SENSORS):
        hp=highpass_signal(y5[i])
        f,a=one_sided_amplitude(hp[lo:hi],FS)
        if fref is None: fref=f
        band=(f>=0.04)&(f<=0.12)
        spectra.append(a/(a[band].max()+1e-15))
    mean=np.mean(np.stack(spectra),axis=0)
    band=(fref>=0.04)&(fref<=0.12)
    fb=float(fref[band][np.argmax(mean[band])])
    return fb,fref,mean

def load_uci308_sample(data_dir:Path,sample_id:int)->tuple[dict,np.ndarray]:
    path=data_dir/"rawdata.csv.gz"
    if not path.is_file(): raise FileNotFoundError(path)
    meta_cols=["sensor","sample","exp","batch","ace_conc","eth_conc","gas","lab","col"]
    time_cols=[f"dR_t{i}" for i in range(1,N_POINTS+1)]
    df=pd.read_csv(path,compression="gzip",usecols=meta_cols+time_cols)
    rows=df.loc[df["sample"]==sample_id].sort_values("sensor")
    if len(rows)!=16 or rows["sensor"].nunique()!=16:
        raise ValueError(f"sample {sample_id}: expected 16 sensors, found {len(rows)}")
    metadata=rows.iloc[0][meta_cols].to_dict()
    X=rows[time_cols].to_numpy(dtype=np.float64)
    return metadata,X

def preprocess_sample(X:np.ndarray)->tuple[np.ndarray,np.ndarray,dict]:
    y5=[]; h=None
    for i in range(X.shape[0]):
        yi,h=anti_alias_decimate(X[i])
        y5.append(yi)
    y5=np.stack(y5)
    # Scale-only normalization preserves the zero baseline required by the ODE.
    scales=np.percentile(np.abs(y5),95,axis=1)
    scales=np.maximum(scales,1e-4)
    yn=(y5/scales[:,None]).astype(np.float32)
    fb,f,sp=estimate_fb(y5)
    return yn,scales,{"fb_peak_hz":fb,"frequency_hz":f.tolist(),"mean_normalized_spectrum":sp.tolist(),
                     "sampling_rate_hz":FS,"anti_alias_cutoff_hz":AA_CUTOFF_HZ,
                     "anti_alias_taps":AA_TAPS,"anti_alias_decimation":DECIMATION}

class FourierPINN(nn.Module):
    def __init__(self,duration_s:float,frequencies_hz:list[float],y_mean:np.ndarray,k_init:np.ndarray,
                 tau_min:float=TAU_MIN_DEFAULT,width:int=128,tau_init:float=3.0):
        super().__init__()
        self.duration_s=float(duration_s)
        self.register_buffer("freqs",torch.tensor(frequencies_hz,dtype=torch.float32))
        in_dim=1+2*len(frequencies_hz)
        self.net=nn.Sequential(
            nn.Linear(in_dim,width),nn.Tanh(),
            nn.Linear(width,width),nn.Tanh(),
            nn.Linear(width,width),nn.Tanh(),
            nn.Linear(width,17)
        )
        for m in self.net:
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        # Start near the observed mean to stabilize the initial physics/data balance.
        with torch.no_grad():
            self.net[-1].bias[:16]=torch.tensor(y_mean,dtype=torch.float32)
            u0=max(float(y_mean[0]),0.03)
            self.net[-1].bias[16]=math.log(math.expm1(u0))
        self.tau_min=float(tau_min)
        tau0=3.0
        self.log_tau=nn.Parameter(torch.full((16,),math.log(tau0-tau_min),dtype=torch.float32))
        # K1 is fixed to one to remove the K-u scale ambiguity.
        k0=np.maximum(np.asarray(k_init,dtype=np.float32),0.05)
        self.log_k=nn.Parameter(torch.log(torch.tensor(k0[1:],dtype=torch.float32)))
    def forward(self,t_norm:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
        t_sec=t_norm*self.duration_s
        phase=2*math.pi*t_sec*self.freqs[None,:]
        feat=torch.cat([t_norm,torch.sin(phase),torch.cos(phase)],dim=1)
        out=self.net(feat)
        yhat=out[:,:16]
        u=F.softplus(out[:,16:17])
        return yhat,u
    def physical_parameters(self)->tuple[torch.Tensor,torch.Tensor]:
        tau=self.tau_min+torch.exp(self.log_tau)
        k=torch.cat([torch.ones(1,device=self.log_k.device),torch.exp(self.log_k)])
        return tau,k

def physics_residual_autograd(model:FourierPINN,t_norm:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    t=t_norm.detach().clone().requires_grad_(True)
    yhat,u=model(t)
    eye=torch.eye(16,device=t.device,dtype=t.dtype)
    grad_out=eye[:,None,:].expand(16,t.shape[0],16)
    dy_dt_norm=torch.autograd.grad(
        outputs=yhat,inputs=t,grad_outputs=grad_out,
        is_grads_batched=True,create_graph=True,retain_graph=True
    )[0].squeeze(-1).transpose(0,1)
    tau,k=model.physical_parameters()
    residual=(tau[None,:]/model.duration_s)*dy_dt_norm-(k[None,:]*u-yhat)
    return residual,yhat,u

def calc_metrics(y_true:np.ndarray,y_pred:np.ndarray)->dict:
    out={}
    for i in range(y_true.shape[1]):
        a=y_true[:,i].astype(float); b=y_pred[:,i].astype(float)
        rmse=float(np.sqrt(np.mean((a-b)**2)))
        ss=float(np.sum((a-a.mean())**2))
        r2=float(1-np.sum((a-b)**2)/ss) if ss>0 else float("nan")
        out[str(i+1)]={"rmse_norm":rmse,"r2":r2}
    return out

def train_sample(y_norm:np.ndarray,fb:float,tau_min:float=TAU_MIN_DEFAULT,
                 seed:int=SEED,max_steps:int=1800,eval_every:int=100,
                 patience:int=8,n_col:int=256,lr:float=1e-3,lambda_multiplier:float=1.0,tau_init:float=3.0)->dict:
    set_seed(seed)
    torch.set_num_threads(1)
    n=len(y_norm[0]); duration_s=(n-1)/FS
    # time grid normalized to [0,1]
    t_all=np.linspace(0,1,n,dtype=np.float32)[:,None]
    y_all=y_norm.T.astype(np.float32)
    rng=np.random.default_rng(seed)
    perm=rng.permutation(n)
    n_train=int(0.8*n)
    train_idx=np.sort(perm[:n_train]); val_idx=np.sort(perm[n_train:])
    y_mean=y_all[train_idx].mean(axis=0)
    k_init=np.maximum(y_mean/max(float(y_mean[0]),0.03),0.05)
    freqs=sorted(set([0.004,0.008,0.015,0.03,0.05,fb,2*fb,3*fb,4*fb,6*fb,8*fb,10*fb]))
    model=FourierPINN(duration_s,freqs,y_mean,k_init,tau_min=tau_min,width=128,tau_init=tau_init)
    logk0=model.log_k.detach().clone()
    t_t=torch.tensor(t_all,dtype=torch.float32)
    y_t=torch.tensor(y_all,dtype=torch.float32)
    train_t=t_t[train_idx]; train_y=y_t[train_idx]
    val_t=t_t[val_idx]; val_y=y_t[val_idx]
    residual_scale=torch.tensor(np.maximum(y_all[train_idx].std(axis=0),0.10),dtype=torch.float32)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-6)
    # Initial objective balance from one data batch and fresh random collocation points.
    with torch.no_grad():
        pred0,_=model(train_t[:min(512,len(train_t))])
        ldata0=float(torch.mean((pred0-train_y[:len(pred0)])**2))
    t0=torch.rand(min(n_col,256),1)
    r0,_,_=physics_residual_autograd(model,t0)
    lphys0=float(torch.mean((r0/residual_scale[None,:])**2).detach())
    lam=float(np.clip(ldata0/max(lphys0,1e-8),1e-4,10.0))*float(lambda_multiplier)
    best=float("inf"); best_state=None; best_step=0; bad=0; history=[]
    for step in range(1,max_steps+1):
        model.train()
        bi=rng.choice(train_idx,size=min(512,len(train_idx)),replace=False)
        tb=t_t[bi]
        yb=y_t[bi]
        optimizer.zero_grad(set_to_none=True)
        yhat_b,_=model(tb)
        ldata=torch.mean((yhat_b-yb)**2)
        tc=torch.rand(n_col,1)
        r,_,_=physics_residual_autograd(model,tc)
        lphys=torch.mean((r/residual_scale[None,:])**2)
        loss=ldata+lam*lphys
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
        optimizer.step()
        if step%eval_every==0 or step==1:
            model.eval()
            with torch.no_grad():
                pv,_=model(val_t)
                vdata=torch.mean((pv-val_y)**2)
            # Physics validation uses a new random collocation set and autograd.
            rv,_,_=physics_residual_autograd(model,torch.rand(min(n_col,256),1))
            vphys=torch.mean((rv/residual_scale[None,:])**2)
            vobj=float((vdata+lam*vphys).detach())
            history.append({"step":step,"train_data":float(ldata.detach()),"train_physics":float(lphys.detach()),
                            "val_data":float(vdata.detach()),"val_physics":float(vphys.detach()),
                            "val_objective":vobj,"lambda_physics":lam})
            if vobj<best-1e-6:
                best=vobj; best_step=step
                best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                bad=0
            else:
                bad+=1
                if bad>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat,u=model(t_t)
        yhat=yhat.numpy(); u=u.numpy().reshape(-1)
    tau,k=model.physical_parameters()
    tau=tau.detach().numpy(); k=k.detach().numpy()
    metrics=calc_metrics(y_all,yhat)
    rmse_raw=np.sqrt(np.mean(((yhat-y_all)*np.percentile(np.abs(y_norm.T),95,axis=0)[None,:])**2,axis=0))
    return {
        "model":model,"yhat_norm":yhat,"u":u,"tau":tau,"K":k,"metrics":metrics,
        "mean_rmse_norm":float(np.sqrt(np.mean((yhat-y_all)**2))),
        "mean_r2":float(np.mean([v["r2"] for v in metrics.values()])),
        "best_validation_objective":best,"best_step":best_step,"steps_run":step,
        "lambda_physics":lam,"initial_loss_data":ldata0,"initial_loss_physics":lphys0,
        "history":history,"residual_scale":residual_scale.numpy()
    }

def validate_frequency(y_norm:np.ndarray,yhat_norm:np.ndarray,u:np.ndarray,K:np.ndarray,
                      tau:np.ndarray,fb:float=FB_REFERENCE)->dict:
    lo=int(EXPOSURE_WINDOW[0]*FS); hi=int(EXPOSURE_WINDOW[1]*FS)
    uhp=highpass_signal(u)
    Au=amplitude_at_frequency(uhp[lo:hi],FS,fb)
    measured=[]; fitted=[]; theory=[]
    for i in range(16):
        yhp=highpass_signal(y_norm[i])
        yhathp=highpass_signal(yhat_norm[:,i])
        Ay=amplitude_at_frequency(yhp[lo:hi],FS,fb)
        Ayhat=amplitude_at_frequency(yhathp[lo:hi],FS,fb)
        measured.append(float(Ay/(max(K[i]*Au,1e-12))))
        fitted.append(float(Ayhat/(max(K[i]*Au,1e-12))))
        theory.append(float(1/math.sqrt(1+(2*math.pi*fb*tau[i])**2)))
    return {"fb":float(fb),"latent_amplitude":float(Au),
            "ratio_measured":measured,"ratio_model":fitted,"ratio_theory":theory,
            "ratio_measured_rmse":float(np.sqrt(np.mean((np.asarray(measured)-np.asarray(theory))**2))),
            "ratio_model_rmse":float(np.sqrt(np.mean((np.asarray(fitted)-np.asarray(theory))**2)))}

def run_all(data_dir:Path,out_dir:Path,sample_ids:list[int],max_steps:int=1200,tau_min:float=TAU_MIN_DEFAULT,lambda_multiplier:float=50.0):
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/"figures").mkdir(exist_ok=True); (out_dir/"tables").mkdir(exist_ok=True); (out_dir/"results").mkdir(exist_ok=True)
    results={}; summary=[]; fit_cache={}
    for sid in sample_ids:
        meta,X=load_uci308_sample(data_dir,sid)
        yn,scales,prep=preprocess_sample(X)
        print(f"TRAIN sample={sid} label={meta['lab']} fb_peak={prep['fb_peak_hz']:.5f} Hz",flush=True)
        trained=train_sample(yn,prep["fb_peak_hz"],tau_min=tau_min,max_steps=max_steps,lambda_multiplier=lambda_multiplier)
        freq=validate_frequency(yn,trained["yhat_norm"],trained["u"],trained["K"],trained["tau"],FB_REFERENCE)
        freq["fb_measured_peak_hz"]=prep["fb_peak_hz"]
        label=str(meta["lab"])
        results[label]={
            "sample":int(sid),"experiment":int(meta["exp"]),"label":label,"batch":str(meta["batch"]),
            "gas":str(meta["gas"]),"acetone_concentration_vol_percent":float(meta["ace_conc"]),
            "ethanol_concentration_vol_percent":float(meta["eth_conc"]),
            "tau":trained["tau"].tolist(),"K":trained["K"].tolist(),"fb":FB_REFERENCE,
            "fb_measured_peak_hz":prep["fb_peak_hz"],
            "ratio_measured":freq["ratio_measured"],"ratio_model":freq["ratio_model"],"ratio_theory":freq["ratio_theory"],
            "ratio_measured_rmse":freq["ratio_measured_rmse"],"ratio_model_rmse":freq["ratio_model_rmse"],
            "frequency_latent_amplitude":freq["latent_amplitude"],
            "tau_min_s":tau_min,"K1_fixed_to_one":True,"u_nonnegative":True,
            "normalization_scales_raw":scales.tolist(),
            "mean_rmse_norm":trained["mean_rmse_norm"],"mean_r2":trained["mean_r2"],
            "lambda_physics":trained["lambda_physics"],"lambda_multiplier":lambda_multiplier,"best_step":trained["best_step"],
            "steps_run":trained["steps_run"],"best_validation_objective":trained["best_validation_objective"],
            "initial_loss_data":trained["initial_loss_data"],"initial_loss_physics":trained["initial_loss_physics"],
            "per_sensor_metrics":trained["metrics"],
            "preprocessing":prep
        }
        summary.append({"sample":sid,"label":label,"batch":str(meta["batch"]),"fb_peak_hz":prep["fb_peak_hz"],
                        "tau_mean_s":float(np.mean(trained["tau"])),"tau_median_s":float(np.median(trained["tau"])),
                        "tau_min_s":float(np.min(trained["tau"])),"tau_max_s":float(np.max(trained["tau"])),
                        "K_mean":float(np.mean(trained["K"])),"mean_rmse_norm":trained["mean_rmse_norm"],
                        "mean_r2":trained["mean_r2"],"lambda_physics":trained["lambda_physics"],
                        "steps_run":trained["steps_run"]})
        fit_cache[label]={"meta":meta,"yn":yn,"yhat":trained["yhat_norm"],"u":trained["u"],
                          "tau":trained["tau"],"K":trained["K"],"scales":scales,"history":trained["history"]}
        # Save per-sample output curves and training history.
        np.savez_compressed(out_dir/"results"/f"part4_{label.replace('/','_')}_curves.npz",
                            time_s=np.arange(yn.shape[1])/FS,y_measured_norm=yn,
                            y_predicted_norm=trained["yhat_norm"],u=trained["u"])
        pd.DataFrame(trained["history"]).to_csv(out_dir/"tables"/f"part4_{label.replace('/','_')}_training_history.csv",index=False)
        # Sensor fit grid and latent u curve.
        fig,axs=plt.subplots(5,1,figsize=(11,10),sharex=True,gridspec_kw={"height_ratios":[1,1,1,1,1.1]})
        tt=np.arange(yn.shape[1])/FS
        for j in range(4):
            for i in range(4):
                ax=axs[j]
                ch=j*4+i
                ax.plot(tt,yn[ch],lw=.7,label="measured" if ch==0 else None)
                ax.plot(tt,trained["yhat_norm"][:,ch],lw=.7,ls="--",label="PINN" if ch==0 else None)
                ax.set_ylabel(f"S{ch+1}")
                ax.grid(alpha=.2)
        axs[0].legend(ncol=2,fontsize=8)
        axs[-1].plot(tt,trained["u"],lw=1.0)
        axs[-1].set_ylabel("u(t)"); axs[-1].set_xlabel("Time (s)"); axs[-1].grid(alpha=.2)
        fig.suptitle(f"UCI 308 sample {sid} ({label}): sensor fit and latent u(t)")
        fig.tight_layout()
        fig.savefig(out_dir/"figures"/f"part4_fit_u_{label.replace('/','_')}.png",dpi=180)
        plt.close(fig)
        # Frequency ratio plot.
        fig,ax=plt.subplots(figsize=(9,4))
        idx=np.arange(1,17)
        ax.plot(idx,freq["ratio_measured"],"o-",label="Measured DFT ratio")
        ax.plot(idx,freq["ratio_model"],"d-.",label="PINN output ratio")
        ax.plot(idx,freq["ratio_theory"],"s--",label="First-order theory")
        ax.set_xlabel("Sensor"); ax.set_ylabel("Amplitude ratio at 0.075 Hz")
        ax.set_xticks(idx); ax.grid(alpha=.25); ax.legend()
        ax.set_title(f"Frequency validation: {label}")
        fig.tight_layout()
        fig.savefig(out_dir/"figures"/f"part4_frequency_validation_{label.replace('/','_')}.png",dpi=180)
        plt.close(fig)
    # Across-sample stability of tau_i.
    labels=list(results.keys())
    tau_mat=np.stack([np.asarray(results[l]["tau"]) for l in labels],axis=0)
    tau_mean=tau_mat.mean(axis=0); tau_sd=tau_mat.std(axis=0,ddof=1)
    cv=100*tau_sd/np.maximum(tau_mean,1e-9)
    tau_table=pd.DataFrame({"sensor":np.arange(1,17),"tau_mean_s":tau_mean,"tau_sd_s":tau_sd,"tau_cv_percent":cv})
    tau_table.to_csv(out_dir/"tables"/"part4_tau_across_samples.csv",index=False)
    pd.DataFrame(summary).to_csv(out_dir/"tables"/"part4_sample_summary.csv",index=False)
    # Combined stability figure.
    fig,ax=plt.subplots(figsize=(10,4))
    for i,l in enumerate(labels):
        ax.plot(np.arange(1,17),results[l]["tau"],"o-",label=l)
    ax.set_xlabel("Sensor"); ax.set_ylabel("Estimated tau (s)")
    ax.set_xticks(np.arange(1,17)); ax.grid(alpha=.25); ax.legend(fontsize=8)
    ax.set_title("Sensor time constants across three UCI 308 gas classes")
    fig.tight_layout(); fig.savefig(out_dir/"figures"/"part4_tau_across_samples.png",dpi=180); plt.close(fig)
    # JSON in assignment schema plus extra provenance.
    (out_dir/"results"/"part4_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    (out_dir/"part4_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    return results,pd.DataFrame(summary),tau_table

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="datasets/uci308")
    ap.add_argument("--out-dir",default=".")
    ap.add_argument("--samples",default="3,35,57")
    ap.add_argument("--steps",type=int,default=1000)
    ap.add_argument("--tau-min",type=float,default=TAU_MIN_DEFAULT)
    ap.add_argument("--lambda-multiplier",type=float,default=50.0)
    args=ap.parse_args()
    ids=[int(x) for x in args.samples.split(",") if x.strip()]
    run_all(Path(args.data_dir),Path(args.out_dir),ids,args.steps,args.tau_min,args.lambda_multiplier)
if __name__=="__main__": main()
