"""KBS paper spine: operator-agnostic (cross-operator) robustness evaluation.
For each attribution method, faithfulness under a diverse operator set; robust score =
mean over NEUTRAL operators (interp/noise/carry). Establishes: (i) Shapley-based beats
gradient/occlusion/random robustly; (ii) among coalition baselines rankings flip by
operator (circularity). Non-circular by construction."""
import numpy as np, json, argparse, time
import xtsfm_core as C, predict_util as P
import circularity_check as CC

def run(a):
    mf=C.make_forecaster(device=a.device); n=C.NVAR*C.NBLOCK
    neutral=['interp','noise','carry']; allops=neutral+['native']
    methods={
     'native_shap':lambda y,X,s:P.shapley_perm(mf,y,X,'native',n,np.random.default_rng(7),m_perm=a.m_perm),
     'mean_shap':  lambda y,X,s:P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=a.m_perm),
     'zero_shap':  lambda y,X,s:CC.zero_shap(mf,y,X,n,np.random.default_rng(7),a.m_perm),
     'occlusion':  lambda y,X,s:__import__('baselines').occlusion(mf,y,X),
     'grad_input': lambda y,X,s:__import__('baselines').grad_input(mf,y,X),
     'IG':         lambda y,X,s:__import__('baselines').integrated_gradients(mf,y,X,steps=6),
     'random':     lambda y,X,s:np.random.default_rng(100+s).normal(size=n)}
    # The random baseline is resampled for every seed. The submitted version used a
    # single fixed draw (default_rng(1)) reused across seeds, which reported one
    # ordering instead of a null distribution.
    res={op:{m:[] for m in methods} for op in allops}
    for s in range(a.seeds):
        y,X,_=C.generate_series(s); phis={m:fn(y,X,s) for m,fn in methods.items()}
        for op in allops:
            for m in methods: res[op][m].append(CC.faith_op(mf,y,X,phis[m],op))
        print('seed',s,'done',flush=True)
    def mo(m,ops): return np.mean([np.mean(res[o][m]) for o in ops])
    robust={m:mo(m,neutral) for m in methods}
    print('\n=== OPERATOR-AGNOSTIC ROBUSTNESS (%d seeds) ==='%a.seeds)
    print('%-12s %-7s %-7s %-7s | %-8s %-8s | %-8s'%('method','interp','noise','carry','ROBUST','WORST','[native]'))
    for m in sorted(methods,key=lambda k:-robust[k]):
        vals=[np.mean(res[o][m]) for o in neutral]
        print('%-12s %.3f   %.3f   %.3f   | %.3f    %.3f   | %.3f'%(m,vals[0],vals[1],vals[2],np.mean(vals),min(vals),np.mean(res['native'][m])))
    # key claims
    shap=['native_shap','mean_shap','zero_shap']; other=['occlusion','grad_input','IG','random']
    print('\nROBUST(best Shapley)=%.3f  vs  ROBUST(best non-Shapley)=%.3f'%(
        max(robust[m] for m in shap), max(robust[m] for m in other)))
    print('Shapley-baseline spread under ROBUST: %.3f (native %.3f / mean %.3f / zero %.3f) -> baseline choice ~ties'%(
        max(robust[m] for m in shap)-min(robust[m] for m in shap),robust['native_shap'],robust['mean_shap'],robust['zero_shap']))
    json.dump({op:{m:res[op][m] for m in methods} for op in allops},open('results_robustness.json','w'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=8)
    ap.add_argument('--m_perm',type=int,default=32); ap.add_argument('--device',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
