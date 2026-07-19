import numpy as np, torch
import xtsfm_core as C

CHUNK = 64  # coalitions per Moirai forward (memory bound; lower if OOM)

def _dev(mf): return next(mf.parameters()).device

@torch.no_grad()
def predict(mf, PT, PF, OT, OF, chunk=CHUNK):
    """Deterministic value function: predictive-distribution MEAN (no sampling)."""
    dev=_dev(mf); M=PT.shape[0]; ps=mf.hparams.patch_size; tgt=PT.shape[-1]; outs=[]
    for i in range(0, M, chunk):
        sl=slice(i, i+chunk); B=PT[sl].shape[0]
        pad=torch.zeros(B,C.T_CTX,dtype=torch.bool,device=dev)
        distr=mf._get_distr(ps,
            torch.as_tensor(PT[sl],dtype=torch.float32,device=dev),
            torch.as_tensor(OT[sl],dtype=torch.bool,device=dev),
            pad, None, None,
            torch.as_tensor(PF[sl],dtype=torch.float32,device=dev),
            torch.as_tensor(OF[sl],dtype=torch.bool,device=dev))
        preds=mf._format_preds(ps, distr.mean.unsqueeze(0), tgt)  # (B,1,future,*tgt)
        outs.append(preds.mean(dim=1)[:,0].detach().cpu().numpy())
        del distr, preds
        if dev.type=='cuda': torch.cuda.empty_cache()
    return np.concatenate(outs)

def cells_of_player(p):
    v=p//C.NBLOCK; b=p%C.NBLOCK; return v, np.arange(b*C.PATCH,(b+1)*C.PATCH)

def build_inputs(y,X,Z,mode):
    M,n=Z.shape
    PT=np.tile(y[None,:,None],(M,1,1)).astype(float)
    PF=np.tile(X[None,:,:],(M,1,1)).astype(float)
    OT=np.ones((M,C.T_CTX,1),bool); OF=np.ones((M,C.T_CTX,C.COV),bool)
    ymean=y.mean(); xmean=X.mean(0)
    for p in range(n):
        v,ts=cells_of_player(p); off=Z[:,p]==0
        if not off.any(): continue
        if v==0:
            if mode=='native': OT[np.ix_(off,ts,[0])]=False
            else: PT[np.ix_(off,ts,[0])]=ymean
        else:
            j=v-1
            if mode=='native': OF[np.ix_(off,ts,[j])]=False
            else: PF[np.ix_(off,ts,[j])]=xmean[j]
    return PT,PF,OT,OF

def value_fn(mf,y,X,Z,mode):
    return predict(mf,*build_inputs(y,X,Z,mode))

def shapley_perm(mf,y,X,mode,n,rng,m_perm=64):
    perms=[rng.permutation(n) for _ in range(m_perm)]; Zs=[]
    for perm in perms:
        cur=np.zeros(n,int); Zs.append(cur.copy())
        for k in range(n):
            cur=cur.copy(); cur[perm[k]]=1; Zs.append(cur.copy())
    vals=value_fn(mf,y,X,np.array(Zs),mode).reshape(m_perm,n+1)
    phi=np.zeros(n)
    for pi,perm in enumerate(perms):
        marg=np.diff(vals[pi])
        for k in range(n): phi[perm[k]]+=marg[k]
    return phi/m_perm
