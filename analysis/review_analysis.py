import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
N_REF, CONTACT_FRAC, FZ_MIN, MIN_TAX, STICK_TOL, GATE = 24, 0.10, 1e-3, 8, 0.3, 0.5
BASE_S, MIN_DROP, K_SD, SMOOTH, CONF, MIN_CELLS_C = 5.0, 0.05, 4.0, 5, 0.25, 5
KS = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5]
R = pd.read_csv("results.csv")
S = pd.read_csv("sensing.csv")[["trial", "target", "F"]]
L = pd.read_csv("tactile_lead.csv")[["trial", "min_stick_frac_t"]]
D = R[["trial", "root", "t_loosen", "t_drop"]].merge(S, on="trial").merge(L, on="trial", how="left")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

def to_grid(a, H, W):
    h, w = a.shape[:2]
    return a[np.ix_(np.clip((np.arange(H) * h / H).astype(int), 0, h - 1), np.clip((np.arange(W) * w / W).astype(int), 0, w - 1))]

def finger(z, k, ki):
    t, ph = z["t"], z["phase"]
    new, fnew = z["new"][:, ki].astype(bool), z["force_new"][:, ki].astype(bool)
    hold = np.where(ph == "hold")[0]
    if not len(hold): return None
    idx_new = np.where(new & (ph == "hold"))[0][:N_REF]
    if len(idx_new) < 3: return None
    t_ref_end = t[idx_new[-1]]
    ref_f = (ph == "hold") & fnew & (t <= t_ref_end)
    if ref_f.sum() < 1: ref_f = (ph == "hold") & (t <= t_ref_end)
    fl = z[f"{k}_flow"].astype(np.float64); H, W = fl.shape[1:3]
    fz_ref = np.abs(z[k][ref_f][:, :, :, 2]).mean(0); fmax = fz_ref.max()
    if fmax <= FZ_MIN: return None
    mask = (fz_ref > CONTACT_FRAC * fmax) & (fz_ref > FZ_MIN)
    if mask.sum() < MIN_TAX: return None
    fm = to_grid(mask, H, W)
    D0 = fl[idx_new].mean(0); dDs = fl[idx_new] - D0
    us = np.median(dDs[:, fm, :], axis=1)
    sig_u = float(np.sqrt((us ** 2).sum(1).mean())); sig_tax = float(np.median(np.sqrt((dDs[:, fm, :] ** 2).sum(2).mean(0))))
    rows = np.where(new & (t > t_ref_end))[0]
    dD = fl[rows][:, fm, :] - D0[fm]
    u = np.median(dD, axis=1); umag = np.hypot(u[:, 0], u[:, 1])
    dev = np.hypot(dD[:, :, 0] - u[:, None, 0], dD[:, :, 1] - u[:, None, 1])
    lag = ((dD - u[:, None, :]) * u[:, None, :]).sum(2) / np.maximum(umag[:, None], 1e-9)
    fz_now = np.abs(z[k][rows][:, :, :, 2])
    incontact = np.stack([to_grid(f > CONTACT_FRAC * fmax, H, W)[fm] for f in fz_now])
    yy, xx = np.where(fm); cy, cx = yy.mean(), xx.mean(); r = np.hypot(yy - cy, xx - cx); edge = r >= np.median(r)
    return dict(t=t[rows], umag=umag, dev=dev, lag=lag, inc=incontact, edge=edge, sig_u=sig_u, sig_tax=sig_tax,
                t_ref_end=t_ref_end, nM=int(fm.sum()))

def stick_cells(fg, k):
    u_thr = max(GATE, k * fg["sig_u"]); tol = np.maximum(STICK_TOL * fg["umag"], k * fg["sig_tax"])
    st = fg["dev"] < tol[:, None]; st[fg["umag"] < u_thr, :] = True
    return st

def series(fgs, vals):
    T = np.unique(np.concatenate([f["t"] for f in fgs])); out = []
    for f, s in zip(fgs, vals):
        i = np.searchsorted(f["t"], T, side="right") - 1
        out.append(np.where(i >= 0, s[np.clip(i, 0, None)], np.nan))
    return T, np.vstack(out)

def alarm(T, s, b0, b1, t0, t1):
    b = s[(T >= b0) & (T < b1)]; b = b[b == b]
    if len(b) < 10: return None
    lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b))
    m = (T >= t0) & (T < t1)
    Tt, st = T[m], pd.Series(s[m]).rolling(SMOOTH, min_periods=SMOOTH).median().values
    run = None
    for ti, v in zip(Tt, st):
        if v == v and v < lim:
            run = ti if run is None else run
            if ti - run >= CONF: return ti
        else: run = None
    return None

recs = []; rows = D if LIMIT is None else D.head(LIMIT)
for n, (_, tr) in enumerate(rows.iterrows()):
    try:
        z = np.load(os.path.join(tr["root"], tr["trial"], "taxels.npz"))
        fgs = [f for f in (finger(z, "index", 0), finger(z, "thumb", 1)) if f is not None]
    except Exception as e:
        print("skip", tr["trial"], e); continue
    if not fgs: print("skip", tr["trial"], "no ref"); continue
    tl, td = tr["t_loosen"], tr["t_drop"]; tt = z["t"]; tend = float(tt[-1])
    fsum = np.abs(z["index"][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][:, :, :, 2]).sum((1, 2))
    f0 = np.median(fsum[(tt >= tl - 2) & (tt < tl)])
    t_ref = max(f["t_ref_end"] for f in fgs)
    rec = dict(trial=tr["trial"], target=tr["target"], F=tr["F"], dropped=td == td, t_loosen=tl, t_drop=td,
               t_online=tr["min_stick_frac_t"], nM_index=fgs[0]["nM"] if len(fgs) > 0 else np.nan,
               nM_thumb=fgs[-1]["nM"] if len(fgs) > 1 else np.nan, nfing=len(fgs))
    for k in KS:
        sts = [stick_cells(f, k) for f in fgs]
        T, Smat = series(fgs, [s.mean(1) for s in sts]); Smin = np.nanmin(Smat, 0)
        def sc(f, s):
            n_in = f["inc"].sum(1); return np.where(n_in >= MIN_CELLS_C, (s & f["inc"]).sum(1) / np.maximum(n_in, 1), np.nan)
        _, Cmat = series(fgs, [sc(f, s) for f, s in zip(fgs, sts)]); Cmin = np.nanmin(Cmat, 0)
        t1 = td if td == td else tend
        ta = alarm(T, Smin, tl - BASE_S, tl, tl, t1)
        tac = alarm(T, Cmin, tl - BASE_S, tl, tl, t1)
        hold = (T >= t_ref) & (T < tl)
        hd = tl - t_ref; fa = None
        if hd >= 4.0:
            mid = t_ref + hd / 2; fa = alarm(T, Smin, t_ref, mid, mid, tl)
        pre = (T >= tl - 1) & (T < tl)
        K = int(k)
        rec.update({f"ta{K}": ta, f"tac{K}": tac, f"hold_fa{K}": (fa is not None) if hd >= 4 else np.nan,
                    f"S_hold_sd{K}": float(np.nanstd(Smin[hold])) if hold.sum() > 5 else np.nan,
                    f"S_hold_min{K}": float(np.nanmin(Smin[hold])) if hold.sum() > 5 else np.nan,
                    f"S_pre{K}": float(np.nanmedian(Smin[pre])) if pre.any() else np.nan,
                    f"frem{K}": float(np.interp(ta, tt, fsum) / f0) if ta is not None else np.nan})
        if ta is not None:
            j = int(np.nanargmin(Smat[:, np.searchsorted(T, ta)])); f, s = fgs[j], sts[j]
            i = max(np.searchsorted(f["t"], ta, side="right") - 1, 0)
            slip = ~s[i]; inc = f["inc"][i]
            rec.update({f"nslip{K}": int(slip.sum()), f"slip_lost{K}": float((slip & ~inc).sum() / max(slip.sum(), 1)),
                        f"stuck_lost{K}": float((~slip & ~inc).sum() / max((~slip).sum(), 1)),
                        f"slip_edge{K}": float((slip & f["edge"]).sum() / max(slip.sum(), 1)),
                        f"slip_lag{K}": float(np.median(f["lag"][i][slip])) if slip.any() else np.nan,
                        f"finger{K}": ["index", "thumb"][j] if len(fgs) == 2 else "one"})
    recs.append(rec); print(f"\r{n + 1}/{len(rows)}", end="", flush=True)
print()
X = pd.DataFrame(recs); X.to_csv("review_trials.csv", index=False)
out = []
def say(s): print(s); out.append(s)
dr = X[X.dropped]
say(f"Trials {len(X)}, dropped {len(dr)}; reference = first {N_REF} fresh marker frames (fixed)")
say(f"|M| marker cells: index median {X.nM_index.median():.0f} (min {X.nM_index.min():.0f}), thumb median {X.nM_thumb.median():.0f} (min {X.nM_thumb.min():.0f})")
for k in (5, 3):
    lead = dr.t_drop - dr[f"ta{k}"]; w = lead >= 1; nd = X[~X.dropped]
    say(f"\n=== k={k} (fixed reference, offline) ===")
    say(f"alarms {X[f'ta{k}'].notna().sum()}/{len(X)}; in drops {dr[f'ta{k}'].notna().sum()}; warned >=1 s {int(w.sum())}/{len(dr)}; after drop {int((lead < 1).sum())}; in no-drop trials {nd[f'ta{k}'].notna().sum()}/{len(nd)}")
    say(f"median warning {lead[w].median():.1f} s (IQR {lead[w].quantile(.25):.1f}-{lead[w].quantile(.75):.1f}); force left {dr.loc[w, f'frem{k}'].median():.2f} (IQR {dr.loc[w, f'frem{k}'].quantile(.25):.2f}-{dr.loc[w, f'frem{k}'].quantile(.75):.2f})")
    h = X[f"hold_fa{k}"].dropna(); say(f"holding false alarms {int(h.sum())}/{len(h)}")
    say(f"S_min during holding: median SD {X[f'S_hold_sd{k}'].median():.4f} (95th {X[f'S_hold_sd{k}'].quantile(.95):.4f}); median minimum {X[f'S_hold_min{k}'].median():.3f} (5th pct {X[f'S_hold_min{k}'].quantile(.05):.3f})")
    if k == 5:
        o = X.dropna(subset=["ta5", "t_online"]); d = (o.ta5 - o.t_online).abs()
        say(f"vs online alarm: both fired {len(o)}, within 0.1 s {int((d <= .1).sum())}, within 0.5 s {int((d <= .5).sum())}; online only {int((X.ta5.isna() & X.t_online.notna()).sum())}, offline only {int((X.ta5.notna() & X.t_online.isna()).sum())}")
    a = X.dropna(subset=[f"ta{k}"])
    say(f"CONTACT-LOSS at alarm (n={len(a)}): slip cells {a[f'nslip{k}'].median():.0f}; slip cells that lost contact median {a[f'slip_lost{k}'].median():.2f} (IQR {a[f'slip_lost{k}'].quantile(.25):.2f}-{a[f'slip_lost{k}'].quantile(.75):.2f}); stuck cells that lost contact {a[f'stuck_lost{k}'].median():.2f}")
    say(f"  slip cells on outer half {a[f'slip_edge{k}'].median():.2f}; median lag {a[f'slip_lag{k}'].median():+.2f} px; fingertip {a[f'finger{k}'].value_counts().to_dict()}")
    c = X[f"tac{k}"]; both = X[f"ta{k}"].notna()
    say(f"  S over in-contact cells only: alarms {c.notna().sum()} (also fired where S fired: {int((c.notna() & both).sum())}/{int(both.sum())}); warned >=1 s {int(((dr.t_drop - dr[f'tac{k}']) >= 1).sum())}")
    say("  S just before release by target: " + ", ".join(f"{t} N: {g[f'S_pre{k}'].median():.3f}" for t, g in X.groupby('target')))
    m = X.dropped & X[f"ta{k}"].isna()
    say(f"  S before release, missed vs warned drops: {X.loc[m, f'S_pre{k}'].median():.3f} vs {dr.loc[w, f'S_pre{k}'].median():.3f}")
open("review_summary.txt", "w").write("\n".join(out) + "\n")
print("\nWrote review_trials.csv and review_summary.txt")
