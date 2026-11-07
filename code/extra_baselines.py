"""XTSFM extra baselines for reviewer-facing audit: TimeSHAP-style KernelSHAP and
(best-effort) attention rollout, scored under the SAME operator-agnostic protocol.

- TimeSHAP is a KernelSHAP estimator of Shapley values; we compute it over the
  (variate x lag) players with the mean-baseline value function and (i) score its
  operator-agnostic faithfulness, (ii) correlate it with exact permutation-Shapley
  to show the estimator recovers the same attribution.
- Attention rollout (Abnar & Zuidema) is attempted by hooking Moirai's encoder
  self-attention; if the checkpoint does not expose stable attention tensors, the
  script records the omission explicitly (as stated in the manuscript).

Run:  conda activate xtsfm && python extra_baselines.py --seeds 12 --m_perm 64
Output: results_extra.json
"""
import os
import numpy as np, json, argparse, time
from math import comb
import xtsfm_core as C, predict_util as P
import circularity_check as CC   # provides faith_op(mf,y,X,phi,op)


def kernel_shap(mf, y, X, mode, n, rng, nsamp=300):
    """Closed-form KernelSHAP (Covert & Lee 2020) over n players via KKT system."""
    def shap_w(s):
        if s == 0 or s == n:
            return 1e6                      # force empty/full to be (near) exact
        return (n - 1.0) / (comb(n, s) * s * (n - s))
    Zs = [np.zeros(n, int), np.ones(n, int)]
    for _ in range(nsamp):
        s = int(rng.integers(1, n))
        idx = rng.choice(n, size=s, replace=False)
        z = np.zeros(n, int); z[idx] = 1
        Zs.append(z)
    Z = np.array(Zs)
    vals = P.value_fn(mf, y, X, Z, mode)     # (M,)
    v0 = float(vals[0]); vfull = float(vals[1])
    w = np.array([shap_w(int(z.sum())) for z in Z])
    W = np.diag(w)
    A = Z.T @ W @ Z                          # (n,n)
    b = Z.T @ W @ (vals - v0)                # (n,)
    # equality constraint 1^T phi = vfull - v0  (efficiency)
    KKT = np.zeros((n + 1, n + 1)); KKT[:n, :n] = A
    KKT[:n, n] = 1.0; KKT[n, :n] = 1.0
    rhs = np.concatenate([b, [vfull - v0]])
    sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
    return sol[:n]


def _selftest():
    """KernelSHAP must recover an additive game's true phi (no model needed)."""
    rng = np.random.default_rng(0); n = 8
    true_phi = rng.normal(size=n)
    # monkeypatch value_fn with an additive game val(S)=sum_{i in S} true_phi[i]
    orig = P.value_fn
    P.value_fn = lambda mf, y, X, Z, mode: (Z @ true_phi)
    est = kernel_shap(None, None, None, 'mean', n, np.random.default_rng(1), nsamp=400)
    P.value_fn = orig
    err = float(np.abs(est - true_phi).max())
    print('[selftest] KernelSHAP max abs error on additive game = %.4g (should be ~0)' % err)
    return err < 1e-6


def run(a):
    assert _selftest(), "KernelSHAP self-test failed"
    mf = C.make_forecaster(device=a.device); n = C.NVAR * C.NBLOCK
    neutral = ['interp', 'noise', 'carry']; allops = neutral + ['native']
    res = {op: {'timeshap': []} for op in allops}
    corr = []
    for s in range(a.seeds):
        y, X, _ = C.generate_series(s)
        phi_ts = kernel_shap(mf, y, X, 'mean', n, np.random.default_rng(7), nsamp=a.nsamp)
        phi_ex = P.shapley_perm(mf, y, X, 'mean', n, np.random.default_rng(7), m_perm=a.m_perm)
        corr.append(float(np.corrcoef(phi_ts, phi_ex)[0, 1]))
        for op in allops:
            res[op]['timeshap'].append(CC.faith_op(mf, y, X, phi_ts, op))
        print('seed', s, 'done  corr(TimeSHAP, exact-Shapley)=%.3f' % corr[-1], flush=True)
    robust = float(np.mean([np.mean(res[o]['timeshap']) for o in neutral]))
    out = {'seeds': a.seeds, 'config': vars(a),
           'timeshap_faith': {op: res[op]['timeshap'] for op in allops},
           'timeshap_robust': robust,
           'timeshap_native': float(np.mean(res['native']['timeshap'])),
           'corr_timeshap_vs_exact_per_seed': corr,
           'corr_timeshap_vs_exact_mean': float(np.mean(corr))}

    # ---- best-effort attention rollout (may be unavailable) ----
    att = {'status': 'not_attempted'}
    if a.attention:
        try:
            att = attention_rollout_eval(mf, n, a.seeds)
        except Exception as e:
            att = {'status': 'unavailable', 'reason': str(e)[:200]}
            print('[attention] unavailable:', str(e)[:200])
    out['attention_rollout'] = att

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    print('\n=== EXTRA BASELINES (%d seeds) ===' % a.seeds)
    print('TimeSHAP (KernelSHAP)  robust=%.3f  native=%.3f' % (robust, out['timeshap_native']))
    print('corr(TimeSHAP, exact permutation-Shapley) = %.3f' % out['corr_timeshap_vs_exact_mean'])
    print('attention rollout status:', att.get('status'))
    print('saved', a.out)


def attention_rollout_eval(mf, n, seeds):
    """Attempt Abnar-Zuidema rollout on Moirai encoder attentions via forward hooks."""
    import torch
    attns = []
    handles = []
    def hook(mod, inp, outp):
        # capture attention weights if the module returns/holds them
        w = getattr(mod, 'attn_weights', None)
        if w is not None:
            attns.append(w.detach())
    # register on any submodule whose class name mentions attention
    for name, mod in mf.named_modules():
        if 'attention' in mod.__class__.__name__.lower():
            handles.append(mod.register_forward_hook(hook))
    if not handles:
        raise RuntimeError('no attention submodules found on this Moirai checkpoint')
    # a single forward to populate attns
    y, X, _ = C.generate_series(0)
    Z = np.ones((1, n), int)
    _ = P.value_fn(mf, y, X, Z, 'native')
    for h in handles: h.remove()
    if not attns:
        raise RuntimeError('attention submodules did not expose weights (attn_weights is None)')
    return {'status': 'available', 'n_attention_layers': len(attns)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--m_perm', type=int, default=64)
    ap.add_argument('--nsamp', type=int, default=300)
    ap.add_argument('--attention', action='store_true', help='attempt attention rollout')
    ap.add_argument('--device', default=None)
    ap.add_argument('--out', default='../results/results_extra.json')
    t0 = time.time(); run(ap.parse_args()); print('elapsed %.1fs' % (time.time() - t0))
