"""Angle 3 test: do different TSFMs agree on attributions, and does a fused
(consensus) attribution generalize across models? Univariate target-lag (6 players),
Moirai vs Chronos. Non-circular: mean-baseline SHAP; faithfulness via mean-mask deletion."""
import numpy as np, torch, argparse, time, json
from itertools import combinations
from math import factorial
from scipy.stats import pearsonr
import xtsfm_core as C
C.NVAR=1; C.COV=0; C.T_CTX=48; C.PATCH=8; C.NBLOCK=6
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
from chronos import ChronosPipeline
NB=6

def gen(seed):
    rng=np.random.default_rng(seed); T=C.T_CTX; t=np.arange(T)
    y=np.sin(2*np.pi*t/12.0)+0.5*np.sin(2*np.pi*t/26.0)+np.cumsum(rng.normal(0,0.3,T))*0.1
    y=(y-y.mean())/(y.std()+1e-8); return y

def moirai_load():
    m=MoiraiModule.from_pretrained('Salesforce/moirai-1.1-R-small')
    mf=MoiraiForecast(prediction_length=1,target_dim=1,feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,context_length=C.T_CTX,module=m,patch_size=C.PATCH,num_samples=64)
    return mf.eval()

@torch.no_grad()
def moirai_val(mf,y,Z):  # Z (M,6) blocks present/masked(mean)
    M=Z.shape[0]; base=np.tile(y[None,:],(M,1)); mu=y.mean()
    for b in range(NB):
        ts=np.arange(b*C.PATCH,(b+1)*C.PATCH); off=Z[:,b]==0
        if off.any(): base[np.ix_(off,ts)]=mu
    PT=torch.tensor(base[:,:,None],dtype=torch.float32); OT=torch.ones(M,C.T_CTX,1,dtype=torch.bool)
    pad=torch.zeros(M,C.T_CTX,dtype=torch.bool)
    d=mf._get_distr(C.PATCH,PT,OT,pad,None,None,None,None)
    return mf._format_preds(C.PATCH,d.mean.unsqueeze(0),1).mean(1)[:,0].numpy()

def chronos_val(pipe,y,Z):
    M=Z.shape[0]; base=np.tile(y[None,:],(M,1)); mu=y.mean()
    for b in range(NB):
        ts=np.arange(b*C.PATCH,(b+1)*C.PATCH); off=Z[:,b]==0
        if off.any(): base[np.ix_(off,ts)]=mu
    torch.manual_seed(0)
    fc=pipe.predict(torch.tensor(base,dtype=torch.float32),prediction_length=1,num_samples=20)
    return fc.median(dim=1).values[:,0].numpy()

def shap_exact(valfn):
    subs=[set(S) for r in range(NB+1) for S in combinations(range(NB),r)]
    Z=np.array([[1 if i in S else 0 for i in range(NB)] for S in subs])
    vals=valfn(Z); vmap={tuple(sorted(S)):vals[i] for i,S in enumerate(subs)}
    phi=np.zeros(NB)
    for i in range(NB):
        for S in subs:
            if i in S: continue
            w=factorial(len(S))*factorial(NB-len(S)-1)/factorial(NB)
            phi[i]+=w*(vmap[tuple(sorted(S|{i}))]-vmap[tuple(sorted(S))])
    return phi

def faith(valfn,phi):
    o=np.argsort(-np.abs(phi)); Z=np.ones((NB+1,NB),int)
    for k in range(1,NB+1): Z[k]=Z[k-1].copy(); Z[k,o[k-1]]=0
    v=valfn(Z); return float(np.abs(v-v[0])[1:].mean())

def run(a):
    mf=moirai_load(); pipe=ChronosPipeline.from_pretrained("amazon/chronos-t5-small",device_map="cpu",torch_dtype=torch.float32)
    agree=[]; rows={'phiM_onM':[],'phiM_onC':[],'phiC_onM':[],'phiC_onC':[],'fused_onM':[],'fused_onC':[]}
    allM=[]; allC=[]   # per-cell Shapley for the cross-model scatter
    for s in range(a.seeds):
        y=gen(s)
        vM=lambda Z: moirai_val(mf,y,Z); vC=lambda Z: chronos_val(pipe,y,Z)
        pM=shap_exact(vM); pC=shap_exact(vC)
        agree.append(pearsonr(pM,pC)[0])
        allM.append([float(x) for x in pM]); allC.append([float(x) for x in pC])
        nz=lambda a:(np.abs(a)-np.abs(a).min())/(np.abs(a).max()-np.abs(a).min()+1e-9)
        pf=(nz(pM)+nz(pC))/2
        rows['phiM_onM'].append(faith(vM,pM)); rows['phiM_onC'].append(faith(vC,pM))
        rows['phiC_onM'].append(faith(vM,pC)); rows['phiC_onC'].append(faith(vC,pC))
        rows['fused_onM'].append(faith(vM,pf)); rows['fused_onC'].append(faith(vC,pf))
        print('seed',s,'agree(corr M vs C)=%.2f'%agree[-1],flush=True)
    print('\n=== CROSS-MODEL ATTRIBUTION (%d seeds) ==='%a.seeds)
    print('mean cross-model attribution agreement (Pearson r): %.3f'%np.mean(agree))
    print('faithfulness (mean-mask deletion) on each model:')
    print('  attribution\\eval   on-Moirai   on-Chronos   MIN(both)')
    for name,km,kc in [('phi_Moirai','phiM_onM','phiM_onC'),('phi_Chronos','phiC_onM','phiC_onC'),('phi_FUSED','fused_onM','fused_onC')]:
        m=np.mean(rows[km]); c=np.mean(rows[kc]); print('  %-16s %.3f       %.3f        %.3f'%(name,m,c,min(m,c)))
    print('\n(FUSED wins the cross-model story if its MIN(both) > each single model attribution)')
    out={'seeds':a.seeds,'agree_per_seed':[float(x) for x in agree],
         'mean_r':float(np.mean(agree)),
         'phi_moirai':allM,'phi_chronos':allC,
         'faith':{k:float(np.mean(v)) for k,v in rows.items()}}
    json.dump(out,open('results_crossmodel.json','w'))
    print('saved results_crossmodel.json (mean r=%.3f, %d seeds x %d cells)'%(np.mean(agree),a.seeds,NB))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=8); run(ap.parse_args())
