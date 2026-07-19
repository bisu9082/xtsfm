"""XTSFM R2: operator-circularity replication on a SECOND covariate-native TSFM (Chronos-2).

Goal: test whether the operator-circularity finding reproduces on a covariate-aware
model from a different family. We reuse the paper's protocol exactly:
  - players = (variate x lag-block) cells on a 1-target + C-covariate grid
  - coalition baselines: native (Chronos-2 native missingness = NaN), mean, zero
  - faithfulness scored under native + 3 NEUTRAL operators (interp / noise / carry)
Circularity reproduces if native-baseline Shapley looks best ONLY under the native
operator and collapses to (or below) mean/zero under the neutral operators.

Chronos-2 native missingness: absent cells are set to NaN in the context DataFrame,
which the model imputes internally -- the covariate-native analog of Moirai's
observed_mask=False channel.

Run a plumbing self-test first (no model download, CPU, seconds):
    python replicate_chronos2.py --mock --seeds 3

Then the real experiment on GPU:
    python replicate_chronos2.py --seeds 12 --m_perm 48 --covariates 4 --device cuda

Outputs results_chronos2_circularity.json (per-seed faithfulness per method/operator).
"""
import numpy as np, json, argparse, time

# ---- grid config (matches the covariate-aware synthetic setup) ----
T_CTX = 48
PATCH = 8
NBLOCK = T_CTX // PATCH          # 6 lag blocks
H = 1                            # forecast horizon

def cells_of_player(p):
    v = p // NBLOCK
    b = p % NBLOCK
    return v, np.arange(b * PATCH, (b + 1) * PATCH)

# ---- synthetic multivariate series: 1 target + C covariates, planted lag structure ----
def generate_series(seed, C):
    rng = np.random.default_rng(seed)
    t = np.arange(T_CTX)
    covs = []
    for c in range(C):
        phase = rng.uniform(0, 2 * np.pi)
        period = rng.choice([8.0, 12.0, 16.0, 26.0])
        x = np.sin(2 * np.pi * t / period + phase) + 0.3 * rng.normal(size=T_CTX)
        covs.append(x)
    X = np.stack(covs, axis=1) if C > 0 else np.zeros((T_CTX, 0))
    # target: autoregressive backbone + weak lagged covariate coupling (planted, weak)
    y = np.sin(2 * np.pi * t / 12.0) + 0.5 * np.sin(2 * np.pi * t / 26.0)
    y = y + np.cumsum(rng.normal(0, 0.3, T_CTX)) * 0.1
    for c in range(C):
        lag = rng.integers(1, 6)
        y[lag:] += 0.15 * X[:-lag, c]
    # standardize each channel
    y = (y - y.mean()) / (y.std() + 1e-8)
    if C > 0:
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return y, X

# ---- apply a removal/coalition operator to build a masked context (T, 1+C) ----
def apply_operator(y, X, removed, op, m_seed=0):
    """removed: bool[n_players]; returns context array (T, 1+C) with NaN where native-absent."""
    C = X.shape[1]
    col_target = y.astype(float).copy()
    cols_cov = [X[:, j].astype(float).copy() for j in range(C)]
    ymean = y.mean(); xmean = X.mean(0) if C > 0 else np.zeros(0)
    # gather removed timesteps per variate
    remv = {v: [] for v in range(1 + C)}
    for p in np.where(removed)[0]:
        v, ts = cells_of_player(p)
        remv[v].extend(list(ts))
    for v in range(1 + C):
        rt = sorted(set(remv[v]))
        if not rt:
            continue
        col = col_target if v == 0 else cols_cov[v - 1]
        base_mean = ymean if v == 0 else xmean[v - 1]
        if op == 'native':
            col[rt] = np.nan                     # Chronos-2 native missingness
        elif op == 'mean':
            col[rt] = base_mean
        elif op == 'zero':
            col[rt] = 0.0
        elif op == 'interp':
            allt = np.arange(T_CTX); s = set(rt)
            kept = np.array([tt for tt in allt if tt not in s])
            col[rt] = np.interp(rt, kept, col[kept]) if len(kept) >= 2 else base_mean
        elif op == 'noise':
            rng = np.random.default_rng(1000 + m_seed * 97 + v)
            col[rt] = col[rt] + rng.normal(0, np.nanstd(col) + 1e-6, len(rt))
        elif op == 'carry':
            for tt in rt:
                col[tt] = col[tt - 1] if tt > 0 else base_mean
        else:
            raise ValueError(op)
    ctx = np.column_stack([col_target] + cols_cov) if C > 0 else col_target[:, None]
    return ctx  # (T, 1+C)


class Chronos2Value:
    """Batched value function: coalition masks -> scalar target forecast at h=1."""
    def __init__(self, mock=False, device='cuda'):
        self.mock = mock
        self.C = None
        if not mock:
            import pandas as pd
            from chronos import Chronos2Pipeline
            self.pd = pd
            self.pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)

    def _mock_forecast(self, ctx):
        # deterministic surrogate: recency- and target-weighted sum (NaN->0),
        # covariate-dependent so covariate cells carry (weak) signal. For plumbing only.
        c = np.nan_to_num(ctx, nan=0.0)
        T, D = c.shape
        w = np.linspace(0.4, 1.0, T)[:, None]
        chan = np.array([1.0] + [0.25] * (D - 1))[None, :]
        return float((c * w * chan).sum() / (w.sum()))

    def value(self, y, X, Z, op):
        """Z: (M, n) coalition masks (1=present). Returns (M,) scalar forecasts under `op`."""
        M, n = Z.shape
        C = X.shape[1]
        self.C = C
        ctxs = [apply_operator(y, X, Z[m] == 0, op, m_seed=m) for m in range(M)]
        if self.mock:
            return np.array([self._mock_forecast(cx) for cx in ctxs])
        pd = self.pd
        # long-format DataFrame: one id per coalition, T rows each
        frames = []
        for m, cx in enumerate(ctxs):
            df = pd.DataFrame({
                'id': m,
                'timestamp': pd.date_range('2020-01-01', periods=T_CTX, freq='W'),
                'target': cx[:, 0],
            })
            for j in range(C):
                df['cov%d' % j] = cx[:, j + 1]
            frames.append(df)
        context_df = pd.concat(frames, ignore_index=True)
        pred = self.pipe.predict_df(
            context_df, prediction_length=H,
            quantile_levels=[0.5], id_column='id',
            timestamp_column='timestamp', target='target',
        )
        # take the q=0.5 (median) forecast at h=1 per id, ordered by id
        col = 'predictions' if 'predictions' in pred.columns else \
              ('0.5' if '0.5' in pred.columns else pred.columns[-1])
        out = (pred.sort_values(['id', 'timestamp'])
                   .groupby('id').head(1).sort_values('id')[col].to_numpy(float))
        return out


def shapley_perm(vf, y, X, mode, n, rng, m_perm):
    perms = [rng.permutation(n) for _ in range(m_perm)]
    Zs = []
    for perm in perms:
        cur = np.zeros(n, int); Zs.append(cur.copy())
        for k in range(n):
            cur = cur.copy(); cur[perm[k]] = 1; Zs.append(cur.copy())
    vals = vf.value(y, X, np.array(Zs), mode).reshape(m_perm, n + 1)
    phi = np.zeros(n)
    for pi, perm in enumerate(perms):
        marg = np.diff(vals[pi])
        for k in range(n):
            phi[perm[k]] += marg[k]
    return phi / m_perm

def faith_op(vf, y, X, phi, op):
    n = len(phi); order = np.argsort(-np.abs(phi))
    states = [np.zeros(n, int)]
    for k in range(n):
        s = states[-1].copy(); s[order[k]] = 1; states.append(s)
    Z = np.array(states)
    v = vf.value(y, X, Z, op)
    return float(np.abs(v - v[0])[1:].mean())

def cohens_d(a, b):
    d = np.array(a) - np.array(b)
    return float(d.mean() / (d.std(ddof=1) + 1e-12))

def run(a):
    C = a.covariates
    n = (1 + C) * NBLOCK
    vf = Chronos2Value(mock=a.mock, device=a.device)
    methods = ['native_shap', 'mean_shap', 'zero_shap']
    baseline_of = {'native_shap': 'native', 'mean_shap': 'mean', 'zero_shap': 'zero'}
    ops = ['interp', 'noise', 'carry', 'native']   # neutral first, native (ref) last
    res = {op: {m: [] for m in methods} for op in ops}
    for s in range(a.seeds):
        y, X = generate_series(s, C)
        phis = {m: shapley_perm(vf, y, X, baseline_of[m], n,
                                np.random.default_rng(7), a.m_perm) for m in methods}
        for op in ops:
            for m in methods:
                res[op][m].append(faith_op(vf, y, X, phis[m], op))
        print('seed', s, 'done', flush=True)

    print('\n=== CHRONOS-2 OPERATOR-CIRCULARITY REPLICATION (%d seeds%s) ==='
          % (a.seeds, ', MOCK' if a.mock else ''))
    neutral = ['interp', 'noise', 'carry']
    summary = {}
    for m in methods:
        nat = np.mean(res['native'][m])
        neu = np.mean([np.mean(res[o][m]) for o in neutral])
        summary[m] = {'native_op': float(nat), 'neutral_mean': float(neu)}
    print('%-12s | native-op | neutral-mean' % 'method')
    for m in methods:
        print('%-12s |   %.3f   |    %.3f' % (m, summary[m]['native_op'], summary[m]['neutral_mean']))
    # circularity verdict
    nat_best_under_native = max(summary, key=lambda k: summary[k]['native_op']) == 'native_shap'
    nat_neu = summary['native_shap']['neutral_mean']
    beaten_under_neutral = (nat_neu < summary['mean_shap']['neutral_mean']) or \
                           (nat_neu < summary['zero_shap']['neutral_mean'])
    print('\nnative-mask best under NATIVE operator : %s' % nat_best_under_native)
    print('native-mask beaten by mean/zero under NEUTRAL: %s' % beaten_under_neutral)
    print('==> operator-circularity REPRODUCES on Chronos-2: %s'
          % (nat_best_under_native and beaten_under_neutral))
    out = {'seeds': a.seeds, 'covariates': C, 'mock': a.mock,
           'summary': summary,
           'raw': {op: {m: res[op][m] for m in methods} for op in ops},
           'circularity_reproduces': bool(nat_best_under_native and beaten_under_neutral)}
    fn = 'results_chronos2_circularity%s.json' % ('_mock' if a.mock else '')
    json.dump(out, open(fn, 'w'), indent=2)
    print('wrote', fn)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--m_perm', type=int, default=48)
    ap.add_argument('--covariates', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mock', action='store_true', help='CPU plumbing self-test, no model download')
    t0 = time.time()
    run(ap.parse_args())
    print('elapsed %.1fs' % (time.time() - t0))
