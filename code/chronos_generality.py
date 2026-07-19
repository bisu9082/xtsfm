"""XTSFM #3 generality: does the Shapley-based lag-attribution framework generalize to a
2nd TSFM (Chronos, univariate, no native mask)? Compare SHAP vs occlusion/grad/random."""
import numpy as np, torch, json, argparse, time
from itertools import combinations
import xtsfm_core as C  # for generate_series
from chronos import ChronosPipeline

TCTX=48; PATCH=8; NB=TCTX//PATCH  # 6 lag blocks (univariate)

def load(): return ChronosPipeline.from_pretrained("amazon/chronos-t5-small",device_map="cpu",torch_dtype=torch.float32)

def predict_batch(pipe,Ctx,ns=20):
    torch.manual_seed(0)
    fc=pipe.predict(torch.tensor(Ctx,dtype=torch.float32),prediction_length=1,num_samples=ns)
    return fc.median(dim=1).values[:,0].numpy()  # (B,)

def build(y,Z):  # Z (M,NB): 1 present,0 masked->mean
    M=Z.shape[0]; base=np.tile(y[None,:],(M,1)); mu=y.mean()
    for b in range(NB):
        ts=slice(b*PATCH,(b+1)*PATCH); off=Z[:,b]==0
        if off.any(): base[np.ix_(off,np.arange(b*PATCH,(b+1)*PATCH))]=mu
    return base

def val(pipe,y,Z): return predict_batch(pipe,build(y,Z))

def shap_exact(pipe,y):
    n=NB; players=list(range(n))
    from math import factorial
    subsets=[]; 
    for r in range(n+1):
        for S in combinations(players,r): subsets.append(set(S))
    # value cache
    keys=[tuple(sorted(S)) for S in subsets]
    Z=np.array([[1 if i in S else 0 for i in range(n)] for S in subsets])
    vals=val(pipe,y,Z); vmap={keys[i]:vals[i] for i in range(len(keys))}
    phi=np.zeros(n)
    for i in players:
        for S in subsets:
            if i in S: continue
            Ss=tuple(sorted(S)); Si=tuple(sorted(S|{i}))
            w=factorial(len(S))*factorial(n-len(S)-1)/factorial(n)
            phi[i]+=w*(vmap[Si]-vmap[Ss])
    return phi

def occlusion(pipe,y):
    vfull=val(pipe,y,np.ones((1,NB),int))[0]
    Z=np.ones((NB,NB),int); 
    for b in range(NB): Z[b,b]=0
    return np.abs(val(pipe,y,Z)-vfull)

def grad_input(pipe,y,eps=1e-2):
    Ys=[y.copy()]; idx=[]
    for t in range(TCTX):
        yy=y.copy(); yy[t]+=eps; Ys.append(yy); idx.append(t)
    vals=predict_batch(pipe,np.stack(Ys)); v0=vals[0]
    g=np.zeros(TCTX)
    for k,t in enumerate(idx): g[t]=(vals[k+1]-v0)/eps
    gi=g*y; return np.array([np.abs(gi[b*PATCH:(b+1)*PATCH]).sum() for b in range(NB)])

def faith(pipe,y,phi):
    o=np.argsort(-np.abs(phi)); Z=np.ones((NB+1,NB),int)
    for k in range(1,NB+1): Z[k]=Z[k-1].copy(); Z[k,o[k-1]]=0
    v=val(pipe,y,Z); return float(np.abs(v-v[0])[1:].mean())

def cd(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

def run(a):
    pipe=load(); t0=time.time()
    M={'shap':shap_exact,'occlusion':occlusion,'grad_input':grad_input,
       'random':lambda p,y:np.random.default_rng(1).normal(size=NB)}
    res={m:[] for m in M}
    for s in range(a.seeds):
        y,_,_=C.generate_series(s)
        for m,fn in M.items(): res[m].append(faith(pipe,y,fn(pipe,y)))
        print('seed',s,{m:round(np.mean(res[m]),3) for m in M},flush=True)
    print('\n=== CHRONOS GENERALITY (%d seeds) ==='%a.seeds)
    for m in sorted(M,key=lambda k:-np.mean(res[k])):
        d=cd(res['shap'],res[m]) if m!='shap' else 0.0
        print(f'  {m:11s} faith={np.mean(res[m]):.3f}  (shap−{m} d={d:+.2f})')
    json.dump({m:res[m] for m in M},open('results_chronos.json','w'))
    print('elapsed %.1fs'%(time.time()-t0))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=8); run(ap.parse_args())
