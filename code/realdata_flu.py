"""XTSFM real-data (climate-flu): native-mask SHAP on Moirai over fluenso_master.
Target=log_H1N1, covariates=[oni,ao,mei]. Faithfulness + 2D (covariate x lag) map."""
import numpy as np, pandas as pd, json, argparse, time
import xtsfm_core as C
# --- reconfigure grid for 1 target + 3 covariates ---
C.NVAR=4; C.COV=3; C.T_CTX=48; C.PATCH=8; C.NBLOCK=C.T_CTX//C.PATCH
import predict_util as P
from scipy.stats import spearmanr

TARGET='log_H1N1'; COVS=['oni','ao','mei']

def load_country_series(df, iso2):
    d=df[df.iso2==iso2].sort_values('date')
    cols=[TARGET]+COVS
    d=d.dropna(subset=cols)
    if len(d)<C.T_CTX+30: return None
    arr=d[cols].to_numpy(float)
    return arr  # (T, 4): col0 target, 1..3 covs

def make_windows(arr, n_win, stride=4):
    T=len(arr); wins=[]
    starts=list(range(0, T-C.T_CTX-1, stride))
    # take last n_win windows (recent)
    for s in starts[-n_win:]:
        ctx=arr[s:s+C.T_CTX].copy()
        # standardize each channel on the window
        mu=ctx.mean(0); sd=ctx.std(0)+1e-8
        ctx=(ctx-mu)/sd
        y=ctx[:,0]; X=ctx[:,1:]
        wins.append((y,X))
    return wins

def faithfulness(mf,y,X,phi):
    n=len(phi); order=np.argsort(-np.abs(phi))
    Z=np.ones((n+1,n),int)
    for k in range(1,n+1): Z[k]=Z[k-1].copy(); Z[k,order[k-1]]=0
    vals=P.value_fn(mf,y,X,Z,'native')
    return float(np.abs(vals-vals[0])[1:].mean())

def cohens_d(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

def run(args):
    df=pd.read_csv(args.data, usecols=['iso2','date',TARGET]+COVS)
    # pick countries with longest clean series
    counts=df.dropna(subset=[TARGET]+COVS).groupby('iso2').size().sort_values(ascending=False)
    isos=[i for i in counts.index[:args.countries]]
    print('countries:', isos)
    mf=C.make_forecaster(device=args.device); n=C.NVAR*C.NBLOCK
    rows=[]; amap=np.zeros((C.NVAR,C.NBLOCK)); ncnt=0
    for iso in isos:
        arr=load_country_series(df,iso)
        if arr is None: continue
        for (y,X) in make_windows(arr, args.win):
            rec={'iso':iso}
            for mode in ['native','mean']:
                phi=P.shapley_perm(mf,y,X,mode,n,np.random.default_rng(0),m_perm=args.m_perm)
                rec[mode]=faithfulness(mf,y,X,phi)
                if mode=='native':
                    amap+=np.abs(phi).reshape(C.NVAR,C.NBLOCK); ncnt+=1
            rphi=np.random.default_rng(1).normal(size=n)
            rec['random']=faithfulness(mf,y,X,rphi)
            rows.append(rec)
        print(iso,'done; windows so far',len(rows))
    amap/=max(ncnt,1)
    nat=[r['native'] for r in rows]; men=[r['mean'] for r in rows]; ran=[r['random'] for r in rows]
    out={'n_windows':len(rows),'faith_native':float(np.mean(nat)),'faith_mean':float(np.mean(men)),
         'faith_random':float(np.mean(ran)),'cohens_d_native_vs_mean':cohens_d(nat,men),
         'attribution_map_varxblock':amap.tolist(),'variates':['log_H1N1']+COVS,
         'per_window':rows}  # each row: {iso, native, mean, random} for block/series bootstrap
    json.dump(out,open('results_realdata_flu.json','w'),indent=2)
    print('\n=== REAL-DATA FLU (%d windows) ==='%len(rows))
    print('faith  native=%.3f  mean=%.3f  random=%.3f   Cohen d(nat vs mean)=%.3f'%(
        out['faith_native'],out['faith_mean'],out['faith_random'],out['cohens_d_native_vs_mean']))
    np.save('attribution_map_flu.npy',amap)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(5,3))
        im=ax.imshow(amap,aspect='auto',cmap='viridis')
        ax.set_yticks(range(C.NVAR)); ax.set_yticklabels(out['variates'])
        ax.set_xticks(range(C.NBLOCK)); ax.set_xticklabels(['b%d'%b for b in range(C.NBLOCK)])
        ax.set_xlabel('lag block (b0=oldest .. b%d=recent)'%(C.NBLOCK-1)); ax.set_title('XTSFM native-mask attribution (climate-flu)')
        plt.colorbar(im,label='|Shapley|'); plt.tight_layout(); plt.savefig('Fig_attribution_map_flu.png',dpi=140)
        print('heatmap saved')
    except Exception as e: print('plot skip',e)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--countries',type=int,default=3)
    ap.add_argument('--win',type=int,default=8)
    ap.add_argument('--m_perm',type=int,default=48)
    ap.add_argument('--device',default=None)
    ap.add_argument('--data',default='../../fluenso/data/fluenso_master.csv')
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
