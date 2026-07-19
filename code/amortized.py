"""XTSFM #4: amortized Shapley estimator (1-forward) trained to match expensive permutation-SHAP.
Demonstrates scalability novelty: amortized phi at ~1000x lower inference cost."""
import numpy as np, torch, torch.nn as nn, time, json, argparse
import xtsfm_core as C, predict_util as P

def gen_dataset(mf,n_series,n,m_perm,seed0=0):
    Xf=[]; Y=[]
    for s in range(n_series):
        y,Xc,_=C.generate_series(seed0+s)
        phi=P.shapley_perm(mf,y,Xc,'native',n,np.random.default_rng(1000+s),m_perm=m_perm)
        feat=np.concatenate([y, Xc.flatten('F')])  # (T + T*COV,)
        Xf.append(feat); Y.append(phi)
    return np.array(Xf,dtype=np.float32), np.array(Y,dtype=np.float32)

class Explainer(nn.Module):
    def __init__(self,din,n):
        super().__init__(); self.net=nn.Sequential(nn.Linear(din,256),nn.ReLU(),
            nn.Linear(256,128),nn.ReLU(),nn.Linear(128,n))
    def forward(self,x): return self.net(x)

def faith(mf,y,X,phi):
    n=len(phi); o=np.argsort(-np.abs(phi)); Z=np.ones((n+1,n),int)
    for k in range(1,n+1): Z[k]=Z[k-1].copy(); Z[k,o[k-1]]=0
    v=P.value_fn(mf,y,X,Z,'native'); return float(np.abs(v-v[0])[1:].mean())

def run(a):
    mf=C.make_forecaster(device=a.device); n=C.NVAR*C.NBLOCK
    t0=time.time()
    Xtr,Ytr=gen_dataset(mf,a.train,n,a.m_perm,seed0=0)
    print('trainset',Xtr.shape,'gen %.1fs'%(time.time()-t0))
    din=Xtr.shape[1]; net=Explainer(din,n)
    xt=torch.tensor(Xtr); yt=torch.tensor(Ytr)
    opt=torch.optim.Adam(net.parameters(),1e-3); lossf=nn.MSELoss()
    for ep in range(a.epochs):
        opt.zero_grad(); out=net(xt); l=lossf(out,yt); l.backward(); opt.step()
        if ep%100==0: print('ep',ep,'mse',round(l.item(),5))
    # eval on held-out seeds: faithfulness amortized(1-forward) vs full SHAP
    net.eval(); fa=[]; ff=[]
    for s in range(a.train, a.train+a.test):
        y,Xc,_=C.generate_series(s)
        feat=np.concatenate([y,Xc.flatten('F')]).astype(np.float32)
        with torch.no_grad(): phi_a=net(torch.tensor(feat[None]))[0].numpy()
        phi_f=P.shapley_perm(mf,y,Xc,'native',n,np.random.default_rng(999+s),m_perm=a.m_perm)
        fa.append(faith(mf,y,Xc,phi_a)); ff.append(faith(mf,y,Xc,phi_f))
    print('=== AMORTIZED (test %d) ==='%a.test)
    print('faith amortized(1-fwd)=%.3f   full-SHAP=%.3f   corr(phi)=%.3f'%(
        np.mean(fa),np.mean(ff),
        float(np.mean([np.corrcoef(net(torch.tensor(np.concatenate([C.generate_series(s)[0],C.generate_series(s)[1].flatten("F")]).astype(np.float32))[None]).detach().numpy()[0],
                                    P.shapley_perm(mf,*C.generate_series(s)[:2],'native',n,np.random.default_rng(999+s),m_perm=a.m_perm))[0,1] for s in range(a.train,a.train+min(a.test,5))]))))
    json.dump({'faith_amortized':float(np.mean(fa)),'faith_full':float(np.mean(ff))},open('results_amortized.json','w'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',type=int,default=60); ap.add_argument('--test',type=int,default=10)
    ap.add_argument('--epochs',type=int,default=600); ap.add_argument('--m_perm',type=int,default=48)
    ap.add_argument('--device',default=None)
    run(ap.parse_args())
