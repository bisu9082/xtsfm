"""XTSFM new headline (Reviewer C): does covariate ATTRIBUTION predict covariate USEFULNESS?
Per window: covariate benefit = |err(no-cov)| - |err(with-cov)|; covariate attribution =
sum |Shapley over covariate cells|. Test their correlation. Resolves the covariate paradox."""
import numpy as np, json, argparse, time
from scipy.stats import pearsonr, spearmanr
import xtsfm_core as C, predict_util as P

def gen(seed):
    # DGP with covariate-driven target; returns (y_ctx, X_ctx, true_next_norm)
    rng=np.random.default_rng(seed); T=C.T_CTX+1; t=np.arange(T); season=np.sin(2*np.pi*t/52.0)
    X=np.zeros((T,C.COV))
    for j in range(C.COV):
        X[:,j]=np.cumsum(rng.normal(0,1,T))*0.3+rng.normal(0,0.5,T); X[:,j]=(X[:,j]-X[:,j].mean())/(X[:,j].std()+1e-8)
    lag1,lag2=2,10; y=np.zeros(T)
    # random per-series covariate strength -> variation in usefulness
    b1=rng.uniform(0,2.4); b2=rng.uniform(0,2.0)
    for i in range(T):
        ar=0.4*y[i-1] if i>=1 else 0.0
        d1=b1*X[i-lag1,0] if i>=lag1 else 0.0
        d2=b2*X[i-lag2,1] if i>=lag2 else 0.0
        y[i]=ar+d1+d2+0.6*season[i]+rng.normal(0,0.3)
    mu=y[:C.T_CTX].mean(); sd=y[:C.T_CTX].std()+1e-8; yn=(y-mu)/sd
    return yn[:C.T_CTX], X[:C.T_CTX], float(yn[C.T_CTX])

def forecast(mf,y,X,use_cov):
    PT=y[None,:,None]; PF=X[None,:,:]
    OT=np.ones((1,C.T_CTX,1),bool); OF=np.ones((1,C.T_CTX,C.COV),bool)
    if not use_cov: OF[:]=False   # mask all covariates (native) -> target-only forecast
    return float(P.predict(mf,PT,PF,OT,OF)[0])

def cov_attr_share(mf,y,X,n,m_perm):
    phi=P.shapley_perm(mf,y,X,'mean',n,np.random.default_rng(7),m_perm=m_perm)  # mean-baseline (robust)
    a=np.abs(phi).reshape(C.NVAR,C.NBLOCK)
    return float(a[1:].sum()), float(a[1:].sum()/(a.sum()+1e-9))  # absolute, share

def run(a):
    mf=C.make_forecaster(device=a.device); n=C.NVAR*C.NBLOCK
    ben=[]; attr=[]; share=[]
    for s in range(a.windows):
        y,X,tn=gen(s)
        yc=forecast(mf,y,X,True); ync=forecast(mf,y,X,False)
        benefit=abs(ync-tn)-abs(yc-tn)   # >0 : covariates helped
        ab,sh=cov_attr_share(mf,y,X,n,a.m_perm)
        ben.append(benefit); attr.append(ab); share.append(sh)
        if s%10==0: print('win',s,'benefit',round(benefit,3),'cov_attr',round(ab,3),flush=True)
    ben=np.array(ben); attr=np.array(attr)
    rp,pp=pearsonr(attr,ben); rs,ps=spearmanr(attr,ben)
    print('\n=== COVARIATE USEFULNESS (%d windows) ==='%a.windows)
    print('mean covariate benefit: %.4f (frac windows help: %.2f)'%(ben.mean(),(ben>0).mean()))
    print('corr(cov_attribution, cov_benefit):  Pearson r=%.3f (p=%.3g)   Spearman=%.3f (p=%.3g)'%(rp,pp,rs,ps))
    json.dump({'benefit':ben.tolist(),'cov_attr':attr.tolist(),'share':share,'pearson':rp,'spearman':rs},open('results_cov_usefulness.json','w'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--windows',type=int,default=40)
    ap.add_argument('--m_perm',type=int,default=48); ap.add_argument('--device',default=None)
    t0=time.time(); run(ap.parse_args()); print('elapsed %.1fs'%(time.time()-t0))
