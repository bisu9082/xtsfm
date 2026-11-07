"""XTSFM fix A: rebut evaluation circularity.
Score faithfulness under a NEUTRAL deletion operator (linear interpolation) that
neither native-mask nor mean-baseline uses. Also separate value-function
(native/mean/zero) from estimator (Shapley/occlusion)."""
import numpy as np, json, argparse, time
import xtsfm_core as C, predict_util as P, baselines as B

def remove_batch(y,X,removed_list,op):
    M=len(removed_list)
    PT=np.tile(y[None,:,None],(M,1,1)).astype(float)
    PF=np.tile(X[None,:,:],(M,1,1)).astype(float)
    OT=np.ones((M,C.T_CTX,1),bool); OF=np.ones((M,C.T_CTX,C.COV),bool)
    ymean=y.mean(); xmean=X.mean(0)
    for m,removed in enumerate(removed_list):
        remv={v:[] for v in range(C.NVAR)}
        for p in np.where(removed)[0]:
            v,ts=P.cells_of_player(p); remv[v].extend(list(ts))
        for v in range(C.NVAR):
            rt=sorted(set(remv[v]))
            if not rt: continue
            col = PT[m,:,0] if v==0 else PF[m,:,v-1]
            if op=='native':
                if v==0: OT[m,rt,0]=False
                else: OF[m,rt,v-1]=False
            elif op=='mean':
                col[rt]= ymean if v==0 else xmean[v-1]
            elif op=='zero':
                col[rt]=0.0
            elif op=='interp':
                allt=np.arange(C.T_CTX); kept=np.array([t for t in allt if t not in set(rt)])
                col[rt]= np.interp(rt,kept,col[kept]) if len(kept)>=2 else col.mean()
            elif op=='noise':
                rng=np.random.default_rng(1000+m*97+v); col[rt]=col[rt]+rng.normal(0,col.std()+1e-6,len(rt))
            elif op=='carry':
                for t in rt: col[t]=col[t-1] if t>0 else col.mean()
            else:
                # Returning the input unchanged for an unknown name silently yields a
                # faithfulness of exactly zero, which reads as a perfectly unfaithful
                # attribution rather than as the typo it is.
                raise ValueError(f"unknown removal operator {op!r}")
    return PT,PF,OT,OF

def faith_op(mf,y,X,phi,op):
    n=len(phi); order=np.argsort(-np.abs(phi))
    states=[np.zeros(n,bool)]
    for k in range(n):
        s=states[-1].copy(); s[order[k]]=True; states.append(s)
    PT,PF,OT,OF=remove_batch(y,X,states,op)
    v=P.predict(mf,PT,PF,OT,OF)
    return float(np.abs(v-v[0])[1:].mean())

def zero_shap(mf,y,X,n,rng,m_perm):
    # Shapley with zero-baseline value function
    perms=[rng.permutation(n) for _ in range(m_perm)]; Zs=[]
    for perm in perms:
        cur=np.zeros(n,int); Zs.append(cur.copy())
        for k in range(n): cur=cur.copy(); cur[perm[k]]=1; Zs.append(cur.copy())
    Z=np.array(Zs)
    # build zero-baseline inputs: masked(0) -> value 0
    M,_=Z.shape; PT=np.tile(y[None,:,None],(M,1,1)).astype(float); PF=np.tile(X[None,:,:],(M,1,1)).astype(float)
    OT=np.ones((M,C.T_CTX,1),bool); OF=np.ones((M,C.T_CTX,C.COV),bool)
    for p in range(n):
        v,ts=P.cells_of_player(p); off=Z[:,p]==0
        if not off.any(): continue
        if v==0: PT[np.ix_(off,ts,[0])]=0.0
        else: PF[np.ix_(off,ts,[v-1])]=0.0
    vals=P.predict(mf,PT,PF,OT,OF).reshape(m_perm,n+1)
    phi=np.zeros(n)
    for pi,perm in enumerate(perms):
        marg=np.diff(vals[pi])
        for k in range(n): phi[perm[k]]+=marg[k]
    return phi/m_perm

def cd(a,b): d=np.array(a)-np.array(b); return float(d.mean()/(d.std(ddof=1)+1e-12))

def run(a):
    mf=C.make_forecaster(device=a.device); n=C.NVAR*C.NBLOCK
    methods={
     'native_shap':lambda y,X,s:P.shapley_perm(mf,y,X,'native',n,np.random.default_rng(7),m_perm=a.m_perm),
     'mean_shap':  lambda y,X,s:P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=a.m_perm),
     'zero_shap':  lambda y,X,s:zero_shap(mf,y,X,n,np.random.default_rng(7),a.m_perm),
     'occlusion':  lambda y,X,s:B.occlusion(mf,y,X),
     'grad_input': lambda y,X,s:B.grad_input(mf,y,X),
     'random':     lambda y,X,s:np.random.default_rng(1000+s).normal(size=n)}
    ops=['interp','noise','carry','native']  # neutral first, native last (ref)
    res={op:{m:[] for m in methods} for op in ops}
    for s in range(a.seeds):
        y,X,_=C.generate_series(s)
        phis={m:fn(y,X,s) for m,fn in methods.items()}
        for op in ops:
            for m in methods: res[op][m].append(faith_op(mf,y,X,phis[m],op))
        print('seed',s,'interp:',{m:round(np.mean(res['interp'][m]),3) for m in ['native_shap','mean_shap','occlusion']},flush=True)
    out={}
    for op in ops:
        print(f'\n=== FAITHFULNESS under {op.upper()} operator (%d seeds) ==='%a.seeds)
        order=sorted(methods,key=lambda m:-np.mean(res[op][m]))
        out[op]={}
        for m in order:
            d=cd(res[op]['native_shap'],res[op][m]) if m!='native_shap' else 0.0
            out[op][m]=float(np.mean(res[op][m]))
            print(f'  {m:12s} faith={np.mean(res[op][m]):.3f}  (native−{m} d={d:+.2f})')
    json.dump({op:{m:res[op][m] for m in methods} for op in ops},open('results_circularity.json','w'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=8)
    ap.add_argument('--m_perm',type=int,default=48); ap.add_argument('--device',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
