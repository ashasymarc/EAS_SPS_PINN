
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.signal import savgol_filter, correlate, correlation_lags
from eas_physics import chamber_response, MOXArray

DATASETS={
 "ethylene_CO":{"file":"ethylene_CO_1Hz.npz","x_name":"CO","x_scale":600.0,"e_scale":20.0},
 "ethylene_methane":{"file":"ethylene_methane_1Hz.npz","x_name":"methane","x_scale":300.0,"e_scale":20.0},
}
SEEDS=[2026,2027,2028]
FRACS=[1.0,0.1,0.03]
LAMBDAS=[0.0,1e-3,1e-2,1e-1,1.0]
CHANNELS=[1]+list(range(3,17))
H=5
BLOCK_S=200
TRAIN_START=1200
TRAIN_END=19440
VAL_START=19440
VAL_END=24000
TEST_START=24000

class Estimator(nn.Module):
 def __init__(self,n_in=15*(2*H+1),hidden=128):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(n_in,hidden),nn.GELU(),
                         nn.Linear(hidden,hidden),nn.GELU(),
                         nn.Linear(hidden,2))
 def forward(self,x):
  return torch.nn.functional.softplus(self.net(x))

def seed_all(seed):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def make_windows(y,mu,sd):
 z=(y-mu)/sd
 pad=np.pad(z,((H,H),(0,0)),mode="edge")
 w=np.lib.stride_tricks.sliding_window_view(pad,2*H+1,axis=0)
 return np.ascontiguousarray(w.reshape(len(y),-1),dtype=np.float32)

def load_ds(root,key):
 spec=DATASETS[key]
 z=np.load(root/spec["file"],allow_pickle=False)
 t=z["time_s"].astype(np.float64)
 gx=np.clip(z["gas_x_ppm"].astype(np.float32),0,spec["x_scale"])
 ge=np.clip(z["gas_e_ppm"].astype(np.float32),0,spec["e_scale"])
 # Ground truth in the chamber, matching the Part 2 chamber model.
 xc=chamber_response(gx,dt=1.0,tau_c=12.0,td_s=0.0)
 ec=chamber_response(ge,dt=1.0,tau_c=12.0,td_s=0.0)
 # Same sensor channel policy and log-conductance transform as Part 2.
 sens=z["sensors"].astype(np.float32)[:,[c-1 for c in CHANNELS]]
 if np.any(sens[TRAIN_START:TEST_START] <= 0) or not np.isfinite(sens[TRAIN_START:]).all():
  raise ValueError("Invalid/nonpositive sensor values in selected channels.")
 y=np.log(np.maximum(sens,1e-8)).astype(np.float32)
 return t,y,xc.astype(np.float32),ec.astype(np.float32),spec

def load_frozen_params(root,key):
 import sys
 sys.path.insert(0,str(root))
 from eas_physics import MOXArray
 ck=torch.load(root/"part2_models.pt",map_location="cpu",weights_only=False)
 m=MOXArray(np.zeros(15),np.zeros(15),np.zeros(15),asymmetric_tau=True)
 m.load_state_dict(ck[key]["state_dict"])
 p={k:v.detach().clone().float() for k,v in m.physical_parameters().items()}
 return p

def make_residual_model(n_channels: int) -> MOXArray:
 # Model adapter: P1 parameters are supplied as a frozen dictionary to residual().
 zeros = np.zeros(n_channels, dtype=np.float32)
 return MOXArray(zeros, zeros, zeros, asymmetric_tau=True)


def physics_residual(cnorm,y,ydot,p,residual_model=None):
 # cnorm[:,0] is gas X and cnorm[:,1] is ethylene, both scaled to [0,1].
 if residual_model is None:
  residual_model = make_residual_model(y.shape[-1])
 return residual_model.residual(
  cnorm[:,0], cnorm[:,1], y, ydot, parameters=p
 )

def pick_blocks(seed,frac):
 starts=np.arange(TRAIN_START,TRAIN_END-BLOCK_S+1,BLOCK_S,dtype=int)
 n=max(1,int(round(len(starts)*frac)))
 rng=np.random.default_rng(seed)
 chosen=np.sort(rng.choice(starts,size=n,replace=False))
 return chosen

def lag_peak(actual,estimated,max_lag=300):
 a=actual-np.mean(actual); b=estimated-np.mean(estimated)
 cc=correlate(b,a,mode="full",method="fft")
 lags=correlation_lags(len(b),len(a),mode="full")
 keep=np.abs(lags)<=max_lag
 lag=int(lags[keep][np.argmax(cc[keep])])
 return lag

def metrics(actual,pred):
 out=[]
 for j in range(2):
  a=actual[:,j].astype(float); b=pred[:,j].astype(float)
  rmse=float(np.sqrt(np.mean((a-b)**2)))
  ss=float(np.sum((a-a.mean())**2))
  r2=float(1-np.sum((a-b)**2)/ss) if ss>0 else float("nan")
  out.append((rmse,r2,lag_peak(a,b)))
 return out

def physics_only_inverse(y,ydot,p):
 # Point-wise nonnegative least squares of all 15 sensor residuals, no network/no labels.
 n=len(y); out=np.zeros((n,2),np.float32)
 g0=p["g0"].numpy(); kx=p["kX"].numpy(); ke=p["kE"].numpy()
 beta=p["beta"].numpy(); tu=p["tau_up"].numpy(); td=p["tau_down"].numpy()
 for i in range(n):
  yi=y[i]; di=ydot[i]
  def obj(c):
   arg=np.maximum(1+ kx*c[0]+ke*c[1],0.05)
   yeq=g0+beta*np.log(arg)
   tau=np.where(yeq>=yi,tu,td)
   r=di-(yeq-yi)/tau
   return float(np.mean(r*r))
  res=minimize(obj,np.array([0.2,0.2]),method="L-BFGS-B",
               bounds=[(0,1),(0,1)],options={"maxiter":40,"ftol":1e-9})
  out[i]=res.x
 return out


def physics_only_inverse_vectorized(y,ydot,p,rscale,steps=350,residual_model=None):
 # Minimize sum_i (r_i/sigma_i)^2 independently at each time; no network or gas labels.
 yt=torch.from_numpy(y.astype(np.float32))
 dt=torch.from_numpy(ydot.astype(np.float32))
 sc=torch.from_numpy(rscale.astype(np.float32))
 if residual_model is None:
  residual_model=make_residual_model(y.shape[1])
 c=torch.nn.Parameter(torch.full((len(y),2),0.25,dtype=torch.float32))
 opt=torch.optim.Adam([c],lr=0.025)
 for _ in range(steps):
  opt.zero_grad()
  rr=physics_residual(torch.clamp(c,min=0),yt,dt,p,residual_model)
  loss=torch.mean((rr/sc)**2)
  loss.backward()
  opt.step()
  with torch.no_grad(): c.clamp_(min=0)
 return c.detach().cpu().numpy()

def run_physics_baseline(root,key):
 t,y,xc,ec,spec=load_ds(root,key)
 p=load_frozen_params(root,key)
 residual_model=make_residual_model(y.shape[1])
 yd=savgol_filter(y,window_length=11,polyorder=3,deriv=1,delta=1.0,axis=0,mode="interp").astype(np.float32)
 rscale=yd[TRAIN_START:TRAIN_END].std(0).clip(1e-4)
 idx=np.arange(TEST_START,len(t))
 pred=physics_only_inverse_vectorized(y[idx],yd[idx],p,rscale,residual_model=residual_model)
 true=np.column_stack([xc[idx]/spec["x_scale"],ec[idx]/spec["e_scale"]]).astype(np.float32)
 met=metrics(true*np.array([spec["x_scale"],spec["e_scale"]]),
             pred*np.array([spec["x_scale"],spec["e_scale"]]))
 rr=physics_residual(torch.from_numpy(pred),torch.from_numpy(y[idx]),torch.from_numpy(yd[idx]),p,residual_model).numpy()
 return {
  "dataset":key,
  "rmse_x_ppm":met[0][0],"r2_x":met[0][1],"lag_x_s":met[0][2],
  "rmse_ethylene_ppm":met[1][0],"r2_ethylene":met[1][1],"lag_ethylene_s":met[1][2],
  "test_physics_residual_norm":float(np.mean((rr/rscale)**2)),
  "prediction":pred,"true":true,"time_s":t[idx].astype(np.float32)
}

def train_one(root,key,frac,lam,seed,epochs=50,patience=9,steps=12,batch=256):
 seed_all(seed)
 t,y,xc,ec,spec=load_ds(root,key)
 p=load_frozen_params(root,key)
 residual_model=make_residual_model(y.shape[1])
 # Sensor and derivative normalization are estimated from the training interval only.
 mu=y[TRAIN_START:TRAIN_END].mean(0)
 sd=y[TRAIN_START:TRAIN_END].std(0).clip(1e-3)
 X=make_windows(y,mu,sd)
 yd=savgol_filter(y,window_length=11,polyorder=3,deriv=1,delta=1.0,axis=0,mode="interp").astype(np.float32)
 rscale=yd[TRAIN_START:TRAIN_END].std(0).clip(1e-4)
 # Normalize residual by train-only per-channel derivative scale.
 Xt=torch.from_numpy(X); Ydt=torch.from_numpy(yd)
 Y=torch.from_numpy(y)
 p={k:v.detach().float() for k,v in p.items()}
 dev="cpu"
 # Labels are chamber concentrations, scaled by gas-specific concentration scales.
 target=np.column_stack([xc/spec["x_scale"],ec/spec["e_scale"]]).astype(np.float32)
 T=torch.from_numpy(target)
 train_idx=np.arange(TRAIN_START,TRAIN_END)
 val_idx=np.arange(VAL_START,VAL_END)
 test_idx=np.arange(TEST_START,len(t))
 blocks=pick_blocks(seed,frac)
 labelled=np.concatenate([np.arange(s,min(s+BLOCK_S,TRAIN_END)) for s in blocks])
 # Validation is reserved from the final 20% of the pre-test training range.
 rng=np.random.default_rng(seed+11)
 model=Estimator().to(dev)
 opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-6)
 rscale_t=torch.from_numpy(rscale.astype(np.float32))
 best=float("inf"); best_state=None; best_epoch=0; bad=0
 nlabel=len(labelled)
 for ep in range(1,epochs+1):
  model.train()
  for st in range(steps):
   li=rng.choice(labelled,size=min(batch,nlabel),replace=(nlabel<batch))
   pi=rng.choice(train_idx,size=batch,replace=False)
   opt.zero_grad()
   pred_l=model(Xt[li])
   ldata=torch.mean((pred_l-T[li])**2)
   if lam>0:
    pred_p=model(Xt[pi])
    rr=physics_residual(pred_p,Y[pi],Ydt[pi],p,residual_model)
    lphys=torch.mean((rr/rscale_t)**2)
    loss=ldata+lam*lphys
   else:
    lphys=torch.tensor(0.0)
    loss=ldata
   loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
   opt.step()
  model.eval()
  with torch.no_grad():
   pv=model(Xt[val_idx])
   lv=torch.mean((pv-T[val_idx])**2)
   if lam>0:
    rv=physics_residual(pv,Y[val_idx],Ydt[val_idx],p,residual_model)
    lphysv=torch.mean((rv/rscale_t)**2)
    val=float(lv+lam*lphysv)
   else:
    lphysv=torch.tensor(0.0)
    val=float(lv)
  if val<best-1e-7:
   best=val; best_epoch=ep; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; bad=0
  else:
   bad+=1
   if bad>=patience: break
 model.load_state_dict(best_state); model.eval()
 with torch.no_grad():
  pred=model(Xt[test_idx]).numpy()
  resid=physics_residual(torch.from_numpy(pred),Y[test_idx],Ydt[test_idx],p,residual_model).numpy()
 # Metrics use labels only after final model selection.
 true=target[test_idx]
 met=metrics(true* np.array([spec["x_scale"],spec["e_scale"]]),
             pred* np.array([spec["x_scale"],spec["e_scale"]]))
 return {
  "dataset":key,"fraction":frac,"lambda":lam,"seed":seed,
  "n_labelled_samples":int(nlabel),"n_labelled_blocks":int(len(blocks)),
  "best_epoch":int(best_epoch),"best_validation_objective":float(best),
  "rmse_x_ppm":met[0][0],"r2_x":met[0][1],"lag_x_s":met[0][2],
  "rmse_ethylene_ppm":met[1][0],"r2_ethylene":met[1][1],"lag_ethylene_s":met[1][2],
  "test_physics_residual_norm":float(np.mean((resid/rscale)**2)),
  "prediction":pred.astype(np.float32),"true":true.astype(np.float32),
  "test_time_s":t[test_idx].astype(np.float32)
 }


def part3(root, key, frac=1.0, lam=0.0, seed=2026, epochs=50,
          patience=9, steps=12, batch=256):
 """Public P2 entry point for one dataset / label-fraction / lambda / seed run.

 This repository API follows the EAS PDF specification. The lecturer-referenced
 starter kit was not distributed to the group, so this explicit signature is
 documented here rather than claimed to match an unavailable starter signature.
 """
 if key not in DATASETS:
  raise ValueError(f"Unknown P2 dataset: {key}. Choose one of {sorted(DATASETS)}.")
 if frac not in FRACS:
  raise ValueError(f"Label fraction must be one of {FRACS}.")
 if lam not in LAMBDAS:
  raise ValueError(f"lambda must be one of {LAMBDAS}.")
 if seed not in SEEDS:
  raise ValueError(f"seed must be one of {SEEDS}.")
 return train_one(root, key, frac, lam, seed,
                  epochs=epochs, patience=patience, steps=steps, batch=batch)

def run_dataset(root,key,epochs=24):
 results=[]; predictions={}; baseline=run_physics_baseline(root,key)
 for frac in FRACS:
  for lam in LAMBDAS:
   for seed in SEEDS:
    print(f"RUN {key} frac={frac} lambda={lam} seed={seed}",flush=True)
    r=part3(root,key,frac,lam,seed,epochs=epochs,patience=6,steps=8,batch=256)
    predictions[(frac,lam,seed)]=r
    results.append({k:v for k,v in r.items() if k not in ["prediction","true","test_time_s"]})
 pd.DataFrame(results).to_csv(root/f"part3_{key}_grid_results.csv",index=False)
 pd.DataFrame([{k:v for k,v in baseline.items() if k not in ["prediction","true","time_s"]}]).to_csv(root/f"part3_{key}_physics_only.csv",index=False)
 np.savez_compressed(root/f"part3_{key}_predictions.npz",
   **{f"pred_{str(f).replace('.','p')}_{str(l).replace('.','p')}_{s}":r["prediction"]
      for (f,l,s),r in predictions.items()},
   **{f"true_{str(f).replace('.','p')}_{str(l).replace('.','p')}_{s}":r["true"]
      for (f,l,s),r in predictions.items()},
   time_s=next(iter(predictions.values()))["test_time_s"])
 return results,predictions,baseline

if __name__=="__main__":
 ap=argparse.ArgumentParser()
 ap.add_argument("--root",required=True); ap.add_argument("--dataset",choices=list(DATASETS),required=True)
 ap.add_argument("--epochs",type=int,default=24)
 a=ap.parse_args()
 run_dataset(Path(a.root),a.dataset,a.epochs)
