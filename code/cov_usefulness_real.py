"""Covariate-usefulness on REAL wastewater (where the paradox lives)."""
import numpy as np, pandas as pd, json, argparse, time
from scipy.stats import pearsonr, spearmanr
import xtsfm_core as C
C.NVAR=5; C.COV=4
import predict_util as P
TARGET='SARS-CoV-2'; COVS=['Dextrorphan','Pheniramine','Codeine','Acetaminophen']

def loc_series(df,loc):
    d=df[df.location==loc].copy(); d['date']=pd.to_datetime(d['date']); d=d.set_index('date').sort_index()
    d=d[[TARGET]+COVS].resample('W').mean().interpolate(limit=3).dropna()
    return d.to_numpy(float) if len(d)>=C.T_CTX+10 else None

def windows(arr,stride=2):
    out=[]
    for s in range(0,len(arr)-C.T_CTX-1,stride):
        w=arr[s:s+C.T_CTX+1]  # +1 for true next
        mu=w[:C.T_CTX].mean(0); sd=w[:C.T_CTX].std(0)+1e-8; wn=(w-mu)/sd
        out.append((wn[:C.T_CTX,0], wn[:C.T_CTX,1:], float(wn[C.T_CTX,0])))
    return out

def forecast(mf,y,X,use_cov):
    OT=np.ones((1,C.T_CTX,1),bool); OF=np.ones((1,C.T_CTX,C.COV),bool)
    if not use_cov: OF[:]=False
    return float(P.predict(mf,y[None,:,None],X[None,:,:],OT,OF)[0])

def run(a):
    df=pd.read_csv(a.data); mf=C.make_forecaster(device=a.device); n=C.NVAR*C.NBLOCK
    ben=[]; attr=[]; used=0
    for loc in df.location.dropna().unique():
        arr=loc_series(df,loc)
        if arr is None: continue
        used+=1
        for (y,X,tn) in windows(arr)[:a.per_loc]:
            yc=forecast(mf,y,X,True); ync=forecast(mf,y,X,False)
            phi=P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=a.m_perm)
            ca=np.abs(phi).reshape(C.NVAR,C.NBLOCK)[1:].sum()
            ben.append(abs(ync-tn)-abs(yc-tn)); attr.append(float(ca))
        print('loc',loc,'windows',len(ben),flush=True)
        if used>=a.locs: break
    ben=np.array(ben); attr=np.array(attr)
    rp,pp=pearsonr(attr,ben); rs,ps=spearmanr(attr,ben)
    print('\n=== REAL WBE COVARIATE USEFULNESS (%d windows) ==='%len(ben))
    print('mean benefit %.4f (help frac %.2f)'%(ben.mean(),(ben>0).mean()))
    print('corr(cov_attr, benefit): Pearson r=%.3f p=%.3g  Spearman=%.3f p=%.3g'%(rp,pp,rs,ps))
    json.dump({'benefit':ben.tolist(),'cov_attr':attr.tolist(),'pearson':rp,'spearman':rs},open('results_cov_useful_wbe.json','w'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='../../tideguard/data/swiss_wbe/data/04_intermediate/Drugs_Viruses_PopNormLoad.csv')
    ap.add_argument('--locs',type=int,default=4); ap.add_argument('--per_loc',type=int,default=20)
    ap.add_argument('--m_perm',type=int,default=48); ap.add_argument('--device',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
