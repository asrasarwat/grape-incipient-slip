import os, sys, glob, json, numpy as np, pandas as pd
OK, OUT = '/media/dataset_storage/toy/grape_rg', os.path.expanduser('~/grape_analysis')
REF_WIN, CONTACT_FRAC, FZ_MIN, MIN_TAX, STICK_TOL = 1.0, 0.10, 1e-3, 8, 0.3
BASE_S, MIN_DROP, K_SD, SMOOTH, CONF, GATE = 5.0, 0.05, 4.0, 5, 0.25, 0.5
K_FEAT = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
P = sorted(glob.glob(OK + '/trial_*'))
print('feature_params (first trial):', json.dumps(json.load(open(P[0] + '/trial_info.json')).get('feature_params'))[:600])
def contact_mask(fz):
    m = fz.max() if fz.size else 0.0
    return np.zeros_like(fz, bool) if m <= FZ_MIN else (fz > CONTACT_FRAC*m) & (fz > FZ_MIN)
def finger(z, k, ki):
    t, ph = z['t'], z['phase']; new, fnew = z['new'][:, ki].astype(bool), z['force_new'][:, ki].astype(bool)
    hold = np.where(ph == 'hold')[0]
    if not len(hold): return None
    t0 = t[hold[0]]; ref = (ph == 'hold') & (t < t0 + REF_WIN); fl = z[f'{k}_flow'].astype(np.float64)
    if (ref & fnew).sum() < 1 or (ref & new).sum() < 3: return None
    mask = contact_mask(np.abs(z[k][ref & fnew][:, :, :, 2]).mean(0))
    if mask.sum() < MIN_TAX: return None
    H, W = fl.shape[1:3]; h, w = mask.shape
    fm = mask[np.ix_(np.clip((np.arange(H)*h/H).astype(int), 0, h-1), np.clip((np.arange(W)*w/W).astype(int), 0, w-1))]
    D0 = fl[ref & new].mean(0); dDs = fl[ref & new] - D0; us = np.median(dDs[:, fm, :], axis=1)
    sig_u = float(np.sqrt((us**2).sum(1).mean())); sig_tax = float(np.median(np.sqrt((dDs[:, fm, :]**2).sum(2).mean(0))))
    rows = new & (t >= t0 + REF_WIN); dD = fl[rows][:, fm, :] - D0[fm]; u = np.median(dD, axis=1)
    return dict(t=t[rows], umag=np.hypot(u[:, 0], u[:, 1]),
                dev=np.hypot(dD[:, :, 0]-u[:, None, 0], dD[:, :, 1]-u[:, None, 1]), sig_u=sig_u, sig_tax=sig_tax)
def stick(fg, k):
    tol = np.maximum(STICK_TOL*fg['umag'], k*fg['sig_tax']); s = (fg['dev'] < tol[:, None]).mean(1)
    s[fg['umag'] < max(GATE, k*fg['sig_u'])] = 1.0; return s
def min_series(fgs, ss):
    T = np.unique(np.concatenate([f['t'] for f in fgs])); V = []
    for f, s in zip(fgs, ss):
        i = np.searchsorted(f['t'], T, side='right') - 1; V.append(np.where(i >= 0, s[np.clip(i, 0, None)], np.nan))
    return T, np.nanmin(np.vstack(V), 0)
def alarm(T, s, b0, b1, t0, t1):
    b = s[(T >= b0) & (T < b1)]
    if len(b) < 10: return None, np.nan, np.nan
    lim = np.median(b) - max(MIN_DROP, K_SD*np.std(b)); m = (T >= t0) & (T < t1)
    st = pd.Series(s[m]).rolling(SMOOTH, min_periods=SMOOTH).median().values; run = None
    for ti, v in zip(T[m], st):
        if v == v and v < lim:
            run = ti if run is None else run
            if ti - run >= CONF: return ti, lim, np.std(b)
        else: run = None
    return None, lim, np.std(b)
rec = []
for p in P:
    d = json.load(open(p + '/trial_info.json')); r = d['regrasp']; z = np.load(p + '/taxels.npz')
    zz = {k: z[k] for k in z.files}; off = d['t0'] if z['t'][0] > 1e8 else 0.0; zz['t'] = z['t'] - off
    fgs = [f for f in (finger(zz, 'index', 0), finger(zz, 'thumb', 1)) if f is not None]
    t_l, t_on, t_c = d['loosen_start_elapsed_s'], r['fire']['fired_elapsed_s'], r['command_elapsed_s']
    T, s = min_series(fgs, [stick(f, K_FEAT) for f in fgs])
    on = pd.read_csv(p + '/regrasp_stick.csv')
    w = (on.elapsed_s >= t_l - BASE_S) & (on.elapsed_s <= t_c)
    i = np.clip(np.searchsorted(T, on.elapsed_s[w].values, side='right') - 1, 0, len(T)-1)
    dif = np.abs(s[i] - on.min_stick_frac[w].values)
    ta, lim, sd = alarm(T, s, t_l - BASE_S, t_l, t_l, t_c + 1.0)
    tr_, _, _ = alarm(on.elapsed_s[w].values, s[i], t_l - BASE_S, t_l, t_l, t_c + 1.0)
    hz = len(on) / (on.elapsed_s.iloc[-1] - on.elapsed_s.iloc[0])
    tb, limb, sdb = alarm(on.elapsed_s.values, on.min_stick_frac.values, t_l - BASE_S, t_l, t_l, t_c + 1.0)
    rec.append(dict(trial=os.path.basename(p)[6:], diam=d['diameter_mm'], t_online=t_on - t_l,
        t_offline=(ta - t_l) if ta else np.nan, t_relog=(tb - t_l) if tb else np.nan, t_off_onclock=(tr_ - t_l) if tr_ else np.nan, log_hz=hz, off_hz=len(T)/(T[-1]-T[0]),
        lim_off=lim, sd_off=sd, sd_on=sdb, med_absdiff=np.median(dif), frac_match=(dif < 0.01).mean(),
        min_off=np.nanmin(s[(T >= t_l) & (T <= t_c)]) if fgs else np.nan,
        min_on=on.min_stick_frac[(on.elapsed_s >= t_l) & (on.elapsed_s <= t_c)].min()))
C = pd.DataFrame(rec); C['diff'] = C.t_offline - C.t_online; C['diff_relog'] = C.t_relog - C.t_online; C['diff_onclock'] = C.t_off_onclock - C.t_online
C.to_csv(f'{OUT}/regrasp_online_offline.csv', index=False)
pd.set_option('display.width', 200); print(C.round(3).to_string(index=False))
print(f'\nsample rate: online log {C.log_hz.median():.1f} Hz, offline series {C.off_hz.median():.1f} Hz')
print(f'\nK_FEAT={K_FEAT}, alarm {K_SD}*sd')
print(f'  series match: median |S_off - S_on| {C.med_absdiff.median():.4f}; samples within 0.01: median {100*C.frac_match.median():.1f}% (min {100*C.frac_match.min():.1f}%)')
for c, n in (('diff', 'offline recompute'), ('diff_onclock', 'offline recompute on online sample times'), ('diff_relog', 'alarm rule on logged online series')):
    dd = C[c].dropna(); print(f'  {n}: fired {len(dd)}/{len(C)}, median diff {dd.median():+.3f} s, |diff|<=0.1 s in {(dd.abs()<=0.1).sum()}/{len(dd)}')
