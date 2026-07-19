"""XTSFM: compare native-mask SHAP against standard XAI baselines on faithfulness."""
import numpy as np, json, time, argparse
import xtsfm_core as C, predict_util as P, baselines as B

def faith(mf,y,X,phi):
    n=len(phi); order=np.argsort(-np.abs(phi))
    Z=np.ones((n+1,n),int)
    for k in range(1,n+1): Z[k]=Z[k-1].copy(); Z[k,order[k-1]]=0
    v=P.value_fn(mf,y,X,Z,'native'); return float(np.abs(v-v[0])[1:].mean())

def cohens_d(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

METHODS={
 'native_shap': lambda mf,y,X,n: P.shapley_perm(mf,y,X,'native',n,np.random.default_rng(7),m_perm=64),
 'mean_shap':   lambda mf,y,X,n: P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=64),
 'occlusion':   lambda mf,y,X,n: B.occlusion(mf,y,X),
 'grad_input':  lambda mf,y,X,n: B.grad_input(mf,y,X),
 'IG':          lambda mf,y,X,n: B.integrated_gradients(mf,y,X,steps=8),
 'random':      lambda mf,y,X,n: np.random.default_rng(1).normal(size=n),
}

def run(args):
    mf=C.make_forecaster(device=args.device); n=C.NVAR*C.NBLOCK
    res={m:[] for m in METHODS}
    for s in range(args.seeds):
        y,X,truth=C.generate_series(s)
        for m,fn in METHODS.items(): res[m].append(faith(mf,y,X,fn(mf,y,X,n)))
        print('seed',s,{m:round(np.mean(res[m]),3) for m in METHODS})
    print('\n=== FAITHFULNESS vs BASELINES (%d seeds) ==='%args.seeds)
    order=sorted(METHODS,key=lambda m:-np.mean(res[m]))
    for m in order:
        d=cohens_d(res['native_shap'],res[m]) if m!='native_shap' else 0.0
        print(f'  {m:12s} faith={np.mean(res[m]):.3f}   (native−{m} d={d:+.2f})')
    json.dump({m:res[m] for m in METHODS},open(args.out,'w'),indent=2)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=5); ap.add_argument('--device',default=None)
    ap.add_argument('--out',default='results_baselines.json')
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
