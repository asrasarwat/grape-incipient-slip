#!/usr/bin/env python3
"""Slip onset along gravity (-dx in cam2) at 0.15 / 0.3 / 1.0 mm; size effect adjusted for target + rate."""
import csv, json, glob, os, numpy as np, warnings
from scipy import stats
warnings.filterwarnings('ignore')
A = os.path.expanduser('~/grape_analysis')
num = lambda v: float(v) if v not in (None, '', 'None', 'nan') else np.nan
meta = {r['trial']: r for r in csv.DictReader(open(f'{A}/size_metrics.csv'))}
THR = (0.15, 0.3, 1.0)
rows = []
for p in sorted(glob.glob(f'{A}/track/*/track2_cam2.csv')):
    name = p.split('/')[-2]
    if name not in meta: continue
    s = json.load(open(p.replace('track2_cam2.csv', 'summary2_cam2.json')))
    C = list(csv.DictReader(open(p)))
    t = np.array([num(c['elapsed_s']) for c in C]); g = -np.array([num(c['dx_mm']) for c in C])
    gm = np.array([np.nanmedian(g[max(0, i - 4):i + 5]) for i in range(len(g))])
    tL, tD = s['t_loosen'], s['t_drop']
    g0 = np.nanmedian(gm[(t >= tL - 1) & (t < tL)]); gm = gm - g0
    jend = int(np.searchsorted(t, tD)) - 1 if tD else len(t) - 1
    m = meta[name]; r = dict(trial=name, d=num(m['d']), target=num(m['target']), rate=num(m['rate']),
                             g_at_drop=float(gm[max(0, jend - 3)]) if jend > 3 else np.nan)
    for th in THR:
        on = None
        if jend > 0 and gm[jend] > th:
            j = jend
            while j > 0 and t[j - 1] >= tL and (gm[j - 1] > th or np.isnan(gm[j - 1])): j -= 1
            on = float(t[j])
        r[f'on_{th}'] = on - tL if on else np.nan
        r[f'left_{th}'] = (tD - on) if (on and tD) else np.nan
    rows.append(r)
with open(f'{A}/thresholds_g.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def model(y):
    d, Y, tg, rt = (np.array([x[k] for x in rows], float) for k in ('d', y, 'target', 'rate'))
    ok = ~(np.isnan(d) | np.isnan(Y) | np.isnan(tg) | np.isnan(rt))
    X = np.column_stack([np.ones(ok.sum()), d[ok], tg[ok], rt[ok]])
    b, *_ = np.linalg.lstsq(X, Y[ok], rcond=None); e = Y[ok] - X @ b; dof = ok.sum() - 4
    se = np.sqrt(np.diag(e @ e / dof * np.linalg.inv(X.T @ X))); p = 2 * stats.t.sf(np.abs(b / se), dof)
    return ok.sum(), b, p
print('GRAVITY-DIRECTION SLIP')
print(f"{'measure':>22} {'n':>4} {'per mm':>9} {'p':>6} | {'target(N)':>9} {'p':>6} | {'rate':>9} {'p':>6}")
for th in THR:
    for k, lab in ((f'on_{th}', f'onset {th} mm (s)'), (f'left_{th}', f'drop after {th} mm (s)')):
        n, b, p = model(k)
        print(f'{lab:>22} {n:>4} {b[1]:+9.3f} {p[1]:6.3f} | {b[2]:+9.3f} {p[2]:6.3f} | {b[3]:+9.1f} {p[3]:6.3f}')
print('\nmedian onset (s after loosen) per size:')
for d in sorted({x['d'] for x in rows}):
    L = [x for x in rows if x['d'] == d]
    print(f'{d:5.0f}  ' + '  '.join(f'{th}mm {np.nanmedian([x[f"on_{th}"] for x in L]):5.1f}' for th in THR)
          + f'   n_onset(0.3) {sum(not np.isnan(x["on_0.3"]) for x in L)}/{len(L)}')
