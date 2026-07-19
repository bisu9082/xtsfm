"""XTSFM real-data: native-mask SHAP vs standard baselines (occlusion, grad_input, IG, mean, random)."""
import numpy as np, pandas as pd, json, argparse, time
import xtsfm_core as C

def setup(kind):
    if kind=='wbe':
        C.NVAR=5; C.COV=4
        return dict(target='SARS-CoV-2', covs=['Dextrorphan','Pheniramine','Codeine','Acetaminophen'],
                    data='../../tideguard/data/swiss_wbe/data/04_intermediate/Drugs_Viruses_PopNormLoad.csv',
                    key='location', datecol='date')
    else:
        C.NVAR=4; C.COV=3
        return dict(target='log_H1N1', covs=['oni','ao','mei'],
                    data='../../fluenso/data/fluenso_master.csv', key='iso2', datecol='date')

def series_for(df,cfg,unit,resample):
    d=df[df[cfg['key']]==unit].copy(); d[cfg['datecol']]=pd.to_datetime(d[cfg['datecol']])
    d=d.set_index(cfg['datecol']).sort_index(); cols=[cfg['target']]+cfg['covs']
    d=d[cols]
    if resample: d=d.resample('W').mean().interpolate(limit=3)
    d=d.dropna()
    return d[cols].to_numpy(float) if len(d)>=C.T_CTX+8 else None

def windows(arr,n,stride=4):
    out=[]
    for s in list(range(0,len(arr)-C.T_CTX-1,stride))[-n:]:
        c=arr[s:s+C.T_CTX].copy(); c=(c-c.mean(0))/(c.std(0)+1e-8); out.append((c[:,0],c[:,1:]))
    return out

def run(args):
    cfg=setup(args.kind)
    import predict_util as P, baselines as B
    def faith(mf,y,X,phi):
        n=len(phi); o=np.argsort(-np.abs(phi)); Z=np.ones((n+1,n),int)
        for k in range(1,n+1): Z[k]=Z[k-1].copy(); Z[k,o[k-1]]=0
        v=P.value_fn(mf,y,X,Z,'native'); return float(np.abs(v-v[0])[1:].mean())
    def cd(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))
    M={'native_shap':lambda mf,y,X,n:P.shapley_perm(mf,y,X,'native',n,np.random.default_rng(7),m_perm=args.m_perm),
       'mean_shap':lambda mf,y,X,n:P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=args.m_perm),
       'occlusion':lambda mf,y,X,n:B.occlusion(mf,y,X),
       'grad_input':lambda mf,y,X,n:B.grad_input(mf,y,X),
       'IG':lambda mf,y,X,n:B.integrated_gradients(mf,y,X,steps=args.ig_steps),
       'random':lambda mf,y,X,n:np.random.default_rng(1).normal(size=n)}
    df=pd.read_csv(args.data or cfg['data']); units=[u for u in df[cfg['key']].dropna().unique()]
    mf=C.make_forecaster(device=args.device); n=C.NVAR*C.NBLOCK
    res={m:[] for m in M}; used=0
    for u in units:
        arr=series_for(df,cfg,u,resample=(args.kind=='wbe'))
        if arr is None: continue
        used+=1
        for (y,X) in windows(arr,args.win):
            for m,fn in M.items(): res[m].append(faith(mf,y,X,fn(mf,y,X,n)))
        print('  unit',u,'done; windows so far',len(res['native_shap']),flush=True)
        if used>=args.units: break
    nw=len(res['native_shap'])
    print('=== REAL-DATA BASELINE COMPARE (%s, %d windows) ==='%(args.kind,nw))
    for m in sorted(M,key=lambda k:-np.mean(res[k])):
        d=cd(res['native_shap'],res[m]) if m!='native_shap' else 0.0
        print(f'  {m:12s} faith={np.mean(res[m]):.3f}  (native−{m} d={d:+.2f})')
    json.dump({m:res[m] for m in M},open('results_baselines_%s.json'%args.kind,'w'),indent=2)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['wbe','flu'],default='wbe')
    ap.add_argument('--units',type=int,default=4); ap.add_argument('--win',type=int,default=10)
    ap.add_argument('--m_perm',type=int,default=32); ap.add_argument('--ig_steps',type=int,default=4); ap.add_argument('--device',default=None)
    ap.add_argument('--data',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
