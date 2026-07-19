"""XTSFM core: synthetic known-DGP generator + Moirai masked-forecast wrapper.
Local/GPU ready. See README_LOCAL.md."""
import numpy as np, torch
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

# ---- config (can be overridden by experiment.py) ----
T_CTX = 48; PATCH = 8; NBLOCK = T_CTX // PATCH
NVAR = 5; COV = NVAR - 1

def generate_series(seed, T=None):
    T = T or (T_CTX + 1)
    rng = np.random.default_rng(seed)
    t = np.arange(T); season = np.sin(2*np.pi*t/52.0)
    X = np.zeros((T, COV))
    for j in range(COV):
        X[:,j] = np.cumsum(rng.normal(0,1,T))*0.3 + rng.normal(0,0.5,T)
        X[:,j] = (X[:,j]-X[:,j].mean())/(X[:,j].std()+1e-8)
    lag1, lag2 = 2, 10                 # recent strong drivers (blocks 5 and 4)
    y = np.zeros(T)
    for i in range(T):
        ar = 0.4*y[i-1] if i>=1 else 0.0
        d1 = 1.7*X[i-lag1,0] if i>=lag1 else 0.0
        d2 = 1.4*X[i-lag2,1] if i>=lag2 else 0.0
        y[i] = ar + d1 + d2 + 0.6*season[i] + rng.normal(0,0.3)
    y = (y-y[:T_CTX].mean())/(y[:T_CTX].std()+1e-8)
    truth = np.zeros((NVAR, NBLOCK))
    truth[0,(T_CTX-1)//PATCH]=1
    truth[1,(T_CTX-lag1)//PATCH]=1
    truth[2,(T_CTX-lag2)//PATCH]=1
    return y[:T_CTX], X[:T_CTX], truth

def make_forecaster(num_samples=256, device=None, model='Salesforce/moirai-1.1-R-small'):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    mod = MoiraiModule.from_pretrained(model)
    mf = MoiraiForecast(prediction_length=1, target_dim=1, feat_dynamic_real_dim=0,
                        past_feat_dynamic_real_dim=COV, context_length=T_CTX,
                        module=mod, patch_size=PATCH, num_samples=num_samples)
    mf.eval().to(device)
    return mf
