"""Standard XAI baselines for XTSFM comparison (black-box, autograd-free).
occlusion, gradient x input (finite-diff), integrated gradients (finite-diff)."""
import numpy as np
import xtsfm_core as C, predict_util as P

def occlusion(mf,y,X):
    n=C.NVAR*C.NBLOCK
    vfull=P.value_fn(mf,y,X,np.ones((1,n),int),'native')[0]
    Z=np.ones((n,n),int)
    for p in range(n): Z[p,p]=0
    return np.abs(P.value_fn(mf,y,X,Z,'native')-vfull)

def _fd_grad(mf,y,X,eps=1e-2):
    Ys=[y.copy()]; Xs=[X.copy()]; idx=[]
    for t in range(C.T_CTX):
        yy=y.copy(); yy[t]+=eps; Ys.append(yy); Xs.append(X.copy()); idx.append(('t',t,0))
    for j in range(C.COV):
        for t in range(C.T_CTX):
            XX=X.copy(); XX[t,j]+=eps; Ys.append(y.copy()); Xs.append(XX); idx.append(('x',t,j))
    PT=np.stack([a[:,None] for a in Ys]); PF=np.stack(Xs)
    M=PT.shape[0]; OT=np.ones((M,C.T_CTX,1),bool); OF=np.ones((M,C.T_CTX,C.COV),bool)
    vals=P.predict(mf,PT,PF,OT,OF); v0=vals[0]
    gt=np.zeros(C.T_CTX); gx=np.zeros((C.T_CTX,C.COV))
    for k,(typ,t,j) in enumerate(idx):
        g=(vals[k+1]-v0)/eps
        if typ=='t': gt[t]=g
        else: gx[t,j]=g
    return gt,gx

def _agg(aT,aX):
    phi=np.zeros((C.NVAR,C.NBLOCK))
    for b in range(C.NBLOCK):
        ts=slice(b*C.PATCH,(b+1)*C.PATCH)
        phi[0,b]=np.abs(aT[ts]).sum()
        for j in range(C.COV): phi[j+1,b]=np.abs(aX[ts,j]).sum()
    return phi.flatten()

def grad_input(mf,y,X):
    gt,gx=_fd_grad(mf,y,X); return _agg(gt*y,gx*X)

def integrated_gradients(mf,y,X,steps=8):
    tT=np.zeros(C.T_CTX); tX=np.zeros((C.T_CTX,C.COV))
    for a in np.linspace(1.0/steps,1.0,steps):
        gt,gx=_fd_grad(mf,a*y,a*X); tT+=gt; tX+=gx
    return _agg(y*tT/steps, X*tX/steps)

if __name__=='__main__':
    import time
    mf=C.make_forecaster(device='cpu'); y,X,truth=C.generate_series(0); t0=time.time()
    print('occlusion[:6]',np.round(occlusion(mf,y,X)[:6],4))
    print('grad_input[:6]',np.round(grad_input(mf,y,X)[:6],4))
    print('IG[:6]        ',np.round(integrated_gradients(mf,y,X,steps=6)[:6],4))
    print('elapsed',round(time.time()-t0,1),'s')
