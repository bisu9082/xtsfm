"""XTSFM real-data (wastewater WBE): native-mask SHAP on Moirai.
Target=virus, covariates=drug metabolites (RQ2 leaders). Decisive test of the
conditional hypothesis: does native-mask win where covariates carry real signal?"""
import numpy as np, pandas as pd, json, argparse, time
import xtsfm_core as C
C.NVAR=5; C.COV=4; C.T_CTX=48; C.PATCH=8; C.NBLOCK=C.T_CTX//C.PATCH
import predict_util as P

TARGET_DEFAULT='Influenza B virus'
COVS=['Dextrorphan','Pheniramine','Codeine','Acetaminophen']

def location_series(df, loc, target):
    d=df[df.location==loc].copy()
    d['date']=pd.to_datetime(d['date'])
    d=d.set_index('date').sort_index()
    cols=[target]+COVS
    d=d[cols].resample('W').mean()
    d=d.interpolate(limit=3).dropna()
    return d[cols].to_numpy(float) if len(d)>=C.T_CTX+8 else None

def make_windows(arr, n_win, stride=4):
    starts=list(range(0, len(arr)-C.T_CTX-1, stride))
    wins=[]
    for s in starts[-n_win:]:
        ctx=arr[s:s+C.T_CTX].copy()
        mu=ctx.mean(0); sd=ctx.std(0)+1e-8; ctx=(ctx-mu)/sd
        wins.append((ctx[:,0], ctx[:,1:]))
    return wins

def faithfulness(mf,y,X,phi):
    n=len(phi); order=np.argsort(-np.abs(phi))
    Z=np.ones((n+1,n),int)
    for k in range(1,n+1): Z[k]=Z[k-1].copy(); Z[k,order[k-1]]=0
    v=P.value_fn(mf,y,X,Z,'native'); return float(np.abs(v-v[0])[1:].mean())

def cohens_d(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

def run(args):
    df=pd.read_csv(args.data)
    locs=[l for l in df.location.dropna().unique()]
    mf=C.make_forecaster(device=args.device); n=C.NVAR*C.NBLOCK
    rows=[]; amap=np.zeros((C.NVAR,C.NBLOCK)); ncnt=0; used=[]
    for loc in locs:
        arr=location_series(df,loc,args.target)
        if arr is None: continue
        used.append(loc)
        for (y,X) in make_windows(arr,args.win):
            rec={'loc':loc}
            for mode in ['native','mean']:
                phi=P.shapley_perm(mf,y,X,mode,n,np.random.default_rng(0),m_perm=args.m_perm)
                rec[mode]=faithfulness(mf,y,X,phi)
                if mode=='native': amap+=np.abs(phi).reshape(C.NVAR,C.NBLOCK); ncnt+=1
            rec['random']=faithfulness(mf,y,X,np.random.default_rng(1).normal(size=n))
            rows.append(rec)
        if len(used)>=args.locs: break
    amap/=max(ncnt,1)
    nat=[r['native'] for r in rows]; men=[r['mean'] for r in rows]; ran=[r['random'] for r in rows]
    out={'target':args.target,'covariates':COVS,'locations':used,'n_windows':len(rows),
         'faith_native':float(np.mean(nat)),'faith_mean':float(np.mean(men)),'faith_random':float(np.mean(ran)),
         'cohens_d_native_vs_mean':cohens_d(nat,men),'attribution_map':amap.tolist(),
         'variates':[args.target]+COVS,
         'per_window':rows}  # each row: {loc, native, mean, random} for block/series bootstrap
    json.dump(out,open('results_realdata_wbe.json','w'),indent=2)
    np.save('attribution_map_wbe.npy',amap)
    print('locations used:',used)
    print('=== REAL-DATA WBE (%d windows, target=%s) ==='%(len(rows),args.target))
    print('faith  native=%.3f  mean=%.3f  random=%.3f   Cohen d(nat vs mean)=%.3f'%(
        out['faith_native'],out['faith_mean'],out['faith_random'],out['cohens_d_native_vs_mean']))
    print('target vs covariate attribution share:',round(amap[0].sum()/amap.sum(),3),'vs',round(amap[1:].sum()/amap.sum(),3))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='../../tideguard/data/swiss_wbe/data/04_intermediate/Drugs_Viruses_PopNormLoad.csv')
    ap.add_argument('--target',default=TARGET_DEFAULT)
    ap.add_argument('--locs',type=int,default=4)
    ap.add_argument('--win',type=int,default=8)
    ap.add_argument('--m_perm',type=int,default=48)
    ap.add_argument('--device',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
