"""XTSFM synthetic experiment runner (local/GPU).
Usage: python experiment.py --seeds 10 --m_perm 64 --num_samples 256 [--device cuda]
"""
import numpy as np, json, time, argparse
from scipy.stats import spearmanr
import xtsfm_core as C, predict_util as P

def faithfulness_deletion(mf,y,X,phi):
    n=len(phi); order=np.argsort(-np.abs(phi))
    Z=np.ones((n+1,n),int)
    for k in range(1,n+1):
        Z[k]=Z[k-1].copy(); Z[k,order[k-1]]=0
    vals=P.value_fn(mf,y,X,Z,'native')
    return float(np.abs(vals-vals[0])[1:].mean())

def correctness(phi,truth):
    g=truth.flatten().astype(float); a=np.abs(phi); K=int(g.sum())
    order=np.argsort(-a)[:K]
    prec=float(g[order].sum()/max(K,1))
    driver=set(np.where(g>0)[0]); topset=set(order.tolist())
    iou=len(driver&topset)/max(len(driver|topset),1)
    rho=spearmanr(a,g).correlation
    return prec,float(iou),float(rho if rho==rho else 0.0)

def cohens_d(a,b):  # paired
    d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

def boot_ci(x,reps=2000,seed=7):
    rng=np.random.default_rng(seed); x=np.array(x)
    bs=[rng.choice(x,len(x),replace=True).mean() for _ in range(reps)]
    return float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))

def run(args):
    mf=C.make_forecaster(num_samples=args.num_samples, device=args.device)
    dev=P._dev(mf); print(f"device={dev} num_samples={args.num_samples} seeds={args.seeds} m_perm={args.m_perm}")
    n=C.NVAR*C.NBLOCK; rows=[]; rng0=np.random.default_rng(123)
    for s in range(args.seeds):
        y,X,truth=C.generate_series(s); rec={'seed':s}
        for mode in ['native','mean']:
            phi=P.shapley_perm(mf,y,X,mode,n,np.random.default_rng(1000+s),m_perm=args.m_perm)
            prec,iou,rho=correctness(phi,truth)
            rec[mode]={'faith':faithfulness_deletion(mf,y,X,phi),'prec':prec,'iou':iou,'rho':rho}
            np.save(f'phi_{mode}_seed{s}.npy',phi)
        rphi=rng0.normal(size=n)
        rec['random']={'faith':faithfulness_deletion(mf,y,X,rphi),'prec':correctness(rphi,truth)[0]}
        rows.append(rec); print('seed',s,rec['native'])
    json.dump(rows,open(args.out,'w'),indent=2)
    # aggregate + stats
    def col(m,k): return [r[m][k] for r in rows if k in r.get(m,{})]
    print('\n=== AGGREGATE (%d seeds) ==='%len(rows))
    for m in ['native','mean','random']:
        line=m.ljust(7)
        for k in ['faith','prec','iou','rho']:
            v=col(m,k)
            if v: line+=f'  {k}={np.mean(v):.3f}'
        print(line)
    nf,mf_=col('native','faith'),col('mean','faith')
    if len(nf)>=2:
        print(f"\nnative vs mean faithfulness: Cohen's d={cohens_d(nf,mf_):.3f}  "
              f"native 95%CI={boot_ci(nf)}  mean 95%CI={boot_ci(mf_)}")
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=10)
    ap.add_argument('--m_perm',type=int,default=64)
    ap.add_argument('--num_samples',type=int,default=256)
    ap.add_argument('--device',default=None)
    ap.add_argument('--out',default='results_synth.json')
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
